"""Ultra-dense 3D 10-operation RV32I 8-bit ALU assembled via hierarchical 3D macro routing.

Combines:
- ``build_dense_alu_core(8)`` (``y_pitch = 4`` vertical-stack ``ADD/SUB/XOR/OR/AND`` + ``cout``)
- Three ``build_dense_mux(3, 8)`` stages forming a full bidirectional ``SLL/SRL/SRA`` barrel shifter
- One ``build_dense_mux(2, 8)`` selecting arithmetic/logic/compare vs shifter output
- Four compact 3D-synthesized control/flag stdcell macros (``alu_op_dec``, ``alu_cmp``,
  ``sh_sel``, ``zero_nor8``), cached via ``functools.lru_cache``
- Automatic 3D PathFinder inter-macro wiring via ``rsceda.eda.route_macros_3d``
"""

from __future__ import annotations

from functools import lru_cache

from circuits.lib.arithmetic.dense_adder import build_dense_alu_core
from circuits.lib.mux.dense_mux import build_dense_mux
from circuits.stdcells.library import build_default_stdcell_library
from rsceda.eda.compiler import compile_netlist_3d
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.eda.netlist import Netlist
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3


@lru_cache(maxsize=1)
def _build_alu_helper_macros() -> tuple[Module, Module, Module, Module]:
    """Synthesize and cache the four tiny 3D control/flag helper macros for ``dense_alu8``."""
    lib = build_default_stdcell_library()

    # 1. alu_op_dec: 4-bit AluOp -> 8 control lines
    nl_dec = Netlist("alu_op_dec")
    op = nl_dec.add_input("op", 4)
    not2_1 = nl_dec.gate("SUB", a=op[1], b=op[2], name="n2_1")
    is_sub = nl_dec.gate("OR2", a=op[3], b=not2_1, name="is_sub")
    o01 = nl_dec.gate("OR2", a=op[0], b=op[1], name="o01")
    nen_sum = nl_dec.gate("OR2", a=o01, b=op[2], name="nen_sum")
    en_p = nl_dec.gate("SUB", a=op[2], b=op[0], name="en_p")
    nen_p = nl_dec.gate("NOT", a=en_p, name="nen_p")
    nen_g = nl_dec.gate("NAND2", a=op[2], b=op[1], name="nen_g")
    is_sh = nl_dec.gate("SUB", a=op[0], b=op[1], name="is_sh")
    is_sll = nl_dec.gate("SUB", a=is_sh, b=op[2], name="is_sll")
    is_slt = nl_dec.gate("SUB", a=not2_1, b=op[0], name="is_slt")
    is_sltu = nl_dec.gate("AND2", a=not2_1, b=op[0], name="is_sltu")
    nl_dec.add_output("is_sub", is_sub)
    nl_dec.add_output("nen_sum", nen_sum)
    nl_dec.add_output("nen_p", nen_p)
    nl_dec.add_output("nen_g", nen_g)
    nl_dec.add_output("is_sh", is_sh)
    nl_dec.add_output("is_sll", is_sll)
    nl_dec.add_output("is_slt", is_slt)
    nl_dec.add_output("is_sltu", is_sltu)

    # 2. alu_cmp: SLT/SLTU bit-0 override + SRA sign-fill
    nl_cmp = Netlist("alu_cmp")
    [c_slt] = nl_cmp.add_input("is_slt", 1)
    [c_sltu] = nl_cmp.add_input("is_sltu", 1)
    [c_sra] = nl_cmp.add_input("is_sra", 1)
    [a7] = nl_cmp.add_input("a7", 1)
    [b7] = nl_cmp.add_input("b7", 1)
    [cout] = nl_cmp.add_input("cout", 1)
    [c0] = nl_cmp.add_input("c0", 1)
    sltu = nl_cmp.gate("NOT", a=cout, name="sltu")
    ab_diff = nl_cmp.gate("XOR2", a=a7, b=b7, name="ab_diff")
    a7_nb7 = nl_cmp.gate("SUB", a=a7, b=b7, name="a7_nb7")
    same_lt = nl_cmp.gate("SUB", a=sltu, b=ab_diff, name="same_lt")
    slt = nl_cmp.gate("OR2", a=a7_nb7, b=same_lt, name="slt")
    t_slt = nl_cmp.gate("AND2", a=c_slt, b=slt, name="t_slt")
    t_sltu = nl_cmp.gate("AND2", a=c_sltu, b=sltu, name="t_sltu")
    cmp_bit = nl_cmp.gate("OR2", a=t_slt, b=t_sltu, name="cmp_bit")
    nl_cmp.add_output("c0_eff", nl_cmp.gate("OR2", a=c0, b=cmp_bit, name="c0_eff"))
    nl_cmp.add_output("fill", nl_cmp.gate("AND2", a=c_sra, b=a7, name="fill"))

    # 3. sh_sel: 3 shamt bits + is_sll -> 3 pairs of (sel0=right, sel1=left) for dense_mux(3, 8)
    nl_sh = Netlist("sh_sel")
    sh = nl_sh.add_input("sh", 3)
    [s_sll] = nl_sh.add_input("is_sll", 1)
    sr_outs, sl_outs = [], []
    for k in range(3):
        sr_outs.append(nl_sh.gate("SUB", a=sh[k], b=s_sll, name=f"sr{k}"))
        sl_outs.append(nl_sh.gate("AND2", a=sh[k], b=s_sll, name=f"sl{k}"))
    nl_sh.add_output("sr", sr_outs)
    nl_sh.add_output("sl", sl_outs)

    # 4. zero_nor8: 8-bit NOR reduction
    nl_zr = Netlist("zero_nor8")
    x = nl_zr.add_input("x", 8)
    o0 = nl_zr.gate("OR2", a=x[0], b=x[1], name="o0")
    o1 = nl_zr.gate("OR2", a=x[2], b=x[3], name="o1")
    o2 = nl_zr.gate("OR2", a=x[4], b=x[5], name="o2")
    o3 = nl_zr.gate("OR2", a=x[6], b=x[7], name="o3")
    o4 = nl_zr.gate("OR2", a=o0, b=o1, name="o4")
    o5 = nl_zr.gate("OR2", a=o2, b=o3, name="o5")
    nl_zr.add_output("zero", nl_zr.gate("NOR2", a=o4, b=o5, name="zero"))

    m_dec = compile_netlist_3d(
        nl_dec, lib, box=(12, 9, 9), io_layout="free_4face", tighten=False, optimize_glass=False
    ).module
    m_cmp = compile_netlist_3d(
        nl_cmp, lib, box=(11, 8, 9), io_layout="free_4face", tighten=False, optimize_glass=False
    ).module
    m_sh = compile_netlist_3d(
        nl_sh, lib, box=(8, 6, 6), io_layout="free_4face", tighten=False, optimize_glass=False
    ).module
    m_zr = compile_netlist_3d(
        nl_zr, lib, box=(8, 6, 6), io_layout="free_4face", tighten=False, optimize_glass=False
    ).module
    return m_dec, m_cmp, m_sh, m_zr


def _place_normalized(
    parent: Module,
    sub: Module,
    *,
    lo_target: tuple[int, int, int],
    name: str,
) -> object:
    b = sub.bounds()
    assert b is not None
    lo, _ = b
    return parent.place(
        sub,
        at=(lo_target[0] - lo.x, lo_target[1] - lo.y, lo_target[2] - lo.z),
        name=name,
    )


def _add_io_repeater(
    m: Module,
    pos: Vec3,
    direction: Direction,
    net: str,
) -> MacroPin:
    m.set_block(pos.down(), Block.solid() if pos.y <= 1 else Block.glass(), allow_shared_solid=True)
    m.set_block(pos, Block.repeater(direction, delay=1), net=net)
    return MacroPin(pos=pos, signal_dir=direction, cell_net=net, is_primary_io=False)


@lru_cache(maxsize=2)
def build_dense_alu(width: int = 8) -> Module:
    """Build an ultra-dense 3D 10-operation RV32I ALU (currently supports ``width = 8``).

    External ports:
    - ``a`` (8-bit INPUT, ``signal_dir=EAST``)
    - ``b`` (8-bit INPUT, ``signal_dir=EAST``)
    - ``op`` (4-bit INPUT, ``signal_dir=EAST``)
    - ``result`` (8-bit OUTPUT, ``signal_dir=SOUTH``)
    - ``zero`` (1-bit OUTPUT, ``signal_dir=SOUTH``)
    """
    if width != 8:
        raise ValueError(f"build_dense_alu currently supports width=8, got {width}")

    m_dec, m_cmp, m_sh, m_zr = _build_alu_helper_macros()
    core_mod = build_dense_alu_core(8, decoded_lsb=True)
    mux3_mod = build_dense_mux(3, 8)
    mux2_mod = build_dense_mux(2, 8)

    m = Module("dense_alu_8")

    # Leave independent approaches to the west inputs and to the decoder
    # outputs while stacking the comparison and shift logic around the core.
    core = _place_normalized(m, core_mod, lo_target=(2, 1, 4), name="core")
    sh_sel = _place_normalized(m, m_sh, lo_target=(-1, 2, 0), name="sh_sel")
    zero_u = _place_normalized(m, m_zr, lo_target=(2, 16, 1), name="zero_u")
    op_dec = _place_normalized(m, m_dec, lo_target=(2, 34, 2), name="op_dec")
    cmp_u = _place_normalized(m, m_cmp, lo_target=(17, 34, 4), name="cmp")

    #    - Slab 1 (z = 17..23): 3 vertically stacked dense_mux(3, 8) shifter stages + out_mux on top!
    sh0 = _place_normalized(m, mux3_mod, lo_target=(2, 1, 17), name="sh0")
    sh1 = _place_normalized(m, mux3_mod, lo_target=(2, 12, 17), name="sh1")
    sh2 = _place_normalized(m, mux3_mod, lo_target=(2, 23, 17), name="sh2")
    out_mux = _place_normalized(m, mux2_mod, lo_target=(2, 34, 17), name="out_mux")

    # 2. Clean external boundary repeater pins:
    #    Inputs on West face (x = -1, signal_dir = EAST); outputs on South face (z = 25, signal_dir = SOUTH)
    a_in_pins: list[MacroPin] = []
    b_in_pins: list[MacroPin] = []
    op_in_pins: list[MacroPin] = []
    for i in range(8):
        a_in_pins.append(_add_io_repeater(m, Vec3(-1, 2 + 4 * i, 10), Direction.EAST, f"ext_a_{i}"))
        b_in_pins.append(_add_io_repeater(m, Vec3(-1, 2 + 4 * i, 14), Direction.EAST, f"ext_b_{i}"))
    for k in range(4):
        op_in_pins.append(_add_io_repeater(m, Vec3(-1, 34 + 2 * k, 4), Direction.EAST, f"ext_op_{k}"))

    res_out_pins: list[MacroPin] = []
    for i in range(8):
        res_out_pins.append(
            _add_io_repeater(m, Vec3(4 + 3 * i, 41, 25), Direction.SOUTH, f"ext_res_{i}")
        )
    zero_out_pin = _add_io_repeater(m, Vec3(14, 18, 0), Direction.NORTH, "ext_zero")

    # 3. Build complete inter-macro netlist
    core_a = MacroPin.from_bus(core, "a", m)
    core_b = MacroPin.from_bus(core, "b", m)
    core_y = MacroPin.from_bus(core, "y", m)
    sh0_a = MacroPin.from_bus(sh0, "a", m)
    sh0_b = MacroPin.from_bus(sh0, "b", m)
    sh0_c = MacroPin.from_bus(sh0, "c", m)
    sh0_y = MacroPin.from_bus(sh0, "y", m)
    sh1_a = MacroPin.from_bus(sh1, "a", m)
    sh1_b = MacroPin.from_bus(sh1, "b", m)
    sh1_c = MacroPin.from_bus(sh1, "c", m)
    sh1_y = MacroPin.from_bus(sh1, "y", m)
    sh2_a = MacroPin.from_bus(sh2, "a", m)
    sh2_b = MacroPin.from_bus(sh2, "b", m)
    sh2_c = MacroPin.from_bus(sh2, "c", m)
    sh2_y = MacroPin.from_bus(sh2, "y", m)
    om_a = MacroPin.from_bus(out_mux, "a", m)
    om_b = MacroPin.from_bus(out_mux, "b", m)
    om_y = MacroPin.from_bus(out_mux, "y", m)
    dec_op = MacroPin.from_bus(op_dec, "op", m)
    shs_in = MacroPin.from_bus(sh_sel, "sh", m)
    shs_sr = MacroPin.from_bus(sh_sel, "sr", m)
    shs_sl = MacroPin.from_bus(sh_sel, "sl", m)
    zr_x = MacroPin.from_bus(zero_u, "x", m)

    nets: list[MacroNet] = []

    # Input bus a[0..7] -> core.a, sh0 (pass, >>1, <<1), and cmp.a7
    for i in range(8):
        sinks = [core_a[i], sh0_a[i]]
        if i >= 1:
            sinks.append(sh0_b[i - 1])
        if i <= 6:
            sinks.append(sh0_c[i + 1])
        if i == 7:
            sinks.append(MacroPin.from_port(cmp_u, "a7", m))
        nets.append(MacroNet(f"a_{i}", a_in_pins[i], sinks))

    # Input bus b[0..7] -> core.b, sh_sel.sh[0..2], cmp.b7
    for i in range(8):
        sinks = [core_b[i]]
        if i < 3:
            sinks.append(shs_in[i])
        if i == 7:
            sinks.append(MacroPin.from_port(cmp_u, "b7", m))
        nets.append(MacroNet(f"b_{i}", b_in_pins[i], sinks))

    # Input bus op[0..3] -> op_dec.op[0..3] (+ op[3] -> cmp.is_sra)
    for k in range(4):
        sinks = [dec_op[k]]
        if k == 3:
            sinks.append(MacroPin.from_port(cmp_u, "is_sra", m))
        nets.append(MacroNet(f"op_{k}", op_in_pins[k], sinks))

    # op_dec control outputs
    nets.append(MacroNet("is_sub", MacroPin.from_port(op_dec, "is_sub", m), [MacroPin.from_port(core, "is_sub", m)]))
    nets.append(MacroNet("nen_sum", MacroPin.from_port(op_dec, "nen_sum", m), [MacroPin.from_port(core, "nen_sum", m)]))
    nets.append(MacroNet("nen_p", MacroPin.from_port(op_dec, "nen_p", m), [MacroPin.from_port(core, "nen_p", m)]))
    nets.append(MacroNet("nen_g", MacroPin.from_port(op_dec, "nen_g", m), [MacroPin.from_port(core, "nen_g", m)]))
    nets.append(MacroNet("is_sh", MacroPin.from_port(op_dec, "is_sh", m), [MacroPin.from_port(out_mux, "sel", m)]))
    nets.append(MacroNet("is_sll", MacroPin.from_port(op_dec, "is_sll", m), [MacroPin.from_port(sh_sel, "is_sll", m)]))
    nets.append(MacroNet("is_slt", MacroPin.from_port(op_dec, "is_slt", m), [MacroPin.from_port(cmp_u, "is_slt", m)]))
    nets.append(MacroNet("is_sltu", MacroPin.from_port(op_dec, "is_sltu", m), [MacroPin.from_port(cmp_u, "is_sltu", m)]))

    # core.cout -> cmp.cout; core.y[0] -> cmp.c0; cmp.c0_eff -> out_mux.a[0]; core.y[1..7] -> out_mux.a[1..7]
    nets.append(MacroNet("cout", MacroPin.from_port(core, "cout", m), [MacroPin.from_port(cmp_u, "cout", m)]))
    nets.append(MacroNet("core_y0", core_y[0], [MacroPin.from_port(cmp_u, "c0", m)]))
    nets.append(MacroNet("c0_eff", MacroPin.from_port(cmp_u, "c0_eff", m), [om_a[0]]))
    for i in range(1, 8):
        nets.append(MacroNet(f"core_y{i}", core_y[i], [om_a[i]]))

    # Shifter stage selects (sel[0] = sr, sel[1] = sl)
    for k, sh_inst in enumerate((sh0, sh1, sh2)):
        sh_sels = MacroPin.from_bus(sh_inst, "sel", m)
        nets.append(MacroNet(f"sh{k}_sr", shs_sr[k], [sh_sels[0]]))
        nets.append(MacroNet(f"sh{k}_sl", shs_sl[k], [sh_sels[1]]))

    # Sign-fill bit -> sh0.b[7], sh1.b[6..7], sh2.b[4..7]
    fill_sinks = [sh0_b[7], sh1_b[6], sh1_b[7], sh2_b[4], sh2_b[5], sh2_b[6], sh2_b[7]]
    nets.append(MacroNet("fill", MacroPin.from_port(cmp_u, "fill", m), fill_sinks))

    # Shifter inter-stage data wiring: sh0 -> sh1 (shift by 2), sh1 -> sh2 (shift by 4), sh2 -> out_mux.b
    for i in range(8):
        s1 = [sh1_a[i]]
        if i >= 2:
            s1.append(sh1_b[i - 2])
        if i <= 5:
            s1.append(sh1_c[i + 2])
        nets.append(MacroNet(f"sh0_y{i}", sh0_y[i], s1))

        s2 = [sh2_a[i]]
        if i >= 4:
            s2.append(sh2_b[i - 4])
        if i <= 3:
            s2.append(sh2_c[i + 4])
        nets.append(MacroNet(f"sh1_y{i}", sh1_y[i], s2))

        nets.append(MacroNet(f"sh2_y{i}", sh2_y[i], [om_b[i]]))

    # Output bus result[0..7] -> external South pins + zero_nor8; zero_u.zero -> external zero pin
    for i in range(8):
        nets.append(MacroNet(f"res_{i}", om_y[i], [res_out_pins[i], zr_x[i]]))
    nets.append(MacroNet("zero", MacroPin.from_port(zero_u, "zero", m), [zero_out_pin]))

    reserved = io_keepout(
        input_pins=[(pin.pos, pin.signal_dir) for pin in (*a_in_pins, *b_in_pins, *op_in_pins)],
        output_pins=[(pin.pos, pin.signal_dir) for pin in (*res_out_pins, zero_out_pin)],
    )

    flow_res = run_macro_flow(
        m,
        nets,
        config=MacroFlowConfig.fixed_margin(
            2,
            2,
            1,
            margin_y_bottom=2,
            max_iters=50,
            max_expansions=100_000,
        ),
        keepout=reserved,
    )
    if not flow_res.success:
        raise RuntimeError(f"build_dense_alu(8) 3D macro routing failed: {flow_res}")
    m = flow_res.module

    m.add_bus("a", [p.pos for p in a_in_pins], PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("b", [p.pos for p in b_in_pins], PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("op", [p.pos for p in op_in_pins], PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("result", [p.pos for p in res_out_pins], PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("zero", zero_out_pin.pos, PortDirection.OUTPUT, signal_dir=Direction.NORTH)
    return m


__all__ = ["build_dense_alu"]
