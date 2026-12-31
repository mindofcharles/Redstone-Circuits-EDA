"""Dense ten-operation ALU with a vertical arithmetic core and a folded shifter."""

from __future__ import annotations

from functools import lru_cache

from circuits.lib.arithmetic.dense_adder import build_dense_alu_core
from circuits.lib.arithmetic.dense_barrel_shifter import build_dense_barrel_shifter
from circuits.lib.arithmetic.dense_shift_stack import (
    build_folded_shift_stack,
    place_operand_face,
    place_result_merge,
    place_shift_disable,
)
from circuits.lib.arithmetic.folded_alu_core import build_folded_alu_core32
from circuits.lib.mux.dense_mux import build_dense_mux
from circuits.stdcells.library import build_default_stdcell_library
from rsceda.eda.compiler import compile_netlist_3d
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.eda.netlist import Netlist
from rsceda.hdl.abutment import connect_abutted_bus_z
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import Module, PlacedInstance, PortDirection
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
) -> PlacedInstance:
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


@lru_cache(maxsize=3)
def build_dense_alu(width: int = 8, *, paired_inputs: bool = False) -> Module:
    """Build a dense ten-operation ALU for 8-bit or 32-bit operands.

    External ports:
    - ``a`` and ``b`` (``width``-bit INPUT)
    - ``a_forward`` (8-bit north-facing OUTPUT on the eight-bit layout)
    - ``op`` (4-bit INPUT, ``signal_dir=EAST``)
    - ``result`` (``width``-bit OUTPUT, north-facing at 8 bits and south-facing at 32 bits)
    - ``zero`` (1-bit OUTPUT)

    At eight bits, ``paired_inputs`` aligns the B input above the A row on the north face.
    """
    if width == 32:
        if paired_inputs:
            raise ValueError("Paired ALU input rows are available at eight bits")
        return _build_wide_dense_alu()
    if width != 8:
        raise ValueError(f"build_dense_alu supports width 8 or 32, got {width}")

    m_dec, m_cmp, m_sh, m_zr = _build_alu_helper_macros()
    core_mod = build_dense_alu_core(8, decoded_lsb=True)

    m = Module("dense_alu_8")

    # The register-file read row enters from the north, above the core.
    core = _place_normalized(m, core_mod, lo_target=(2, 1, 2), name="core")
    sh_sel = _place_normalized(m, m_sh, lo_target=(-1, 2, 0), name="sh_sel")
    zero_u = _place_normalized(m, m_zr, lo_target=(16, 33, 22), name="zero_u")
    op_dec = _place_normalized(m, m_dec, lo_target=(2, 32, 1), name="op_dec")
    cmp_u = _place_normalized(m, m_cmp, lo_target=(16, 33, 0), name="cmp")
    shift = m.place(build_folded_shift_stack(), at=(6, 1, 15), name="shift")

    a_in_pins, a_drives, a_fanout = place_operand_face(
        m, shift.bus_positions("a"), forward_along_z=paired_inputs,
    )
    b_in_pins: list[MacroPin] = []
    op_in_pins: list[MacroPin] = []
    b_direction = Direction.SOUTH if paired_inputs else Direction.EAST
    for i, a_pin in enumerate(a_in_pins):
        b_pos = Vec3(a_pin.pos.x, 31, -1) if paired_inputs else Vec3(-1, 2 + 4 * i, 12)
        b_in_pins.append(_add_io_repeater(m, b_pos, b_direction, f"ext_b_{i}"))
    for k in range(4):
        op_in_pins.append(_add_io_repeater(m, Vec3(-1, 32 + 2 * k, 3), Direction.EAST, f"ext_op_{k}"))

    zero_out_pin = _add_io_repeater(m, Vec3(28, 36, 21), Direction.EAST, "ext_zero")

    core_a = MacroPin.from_bus(core, "a", m)
    core_b = MacroPin.from_bus(core, "b", m)
    core_y = MacroPin.from_bus(core, "y", m)
    sh0_a = MacroPin.from_bus(shift, "a", m)
    sh0_b = MacroPin.from_bus(shift, "b", m)
    sh0_c = MacroPin.from_bus(shift, "c", m)
    shift_out = MacroPin.from_bus(shift, "y", m)
    core_result, res_out_pins, zero_taps = place_result_merge(m, shift_out)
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
        nets.append(MacroNet(f"a_{i}", a_drives[i], sinks))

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
    nets.append(MacroNet("is_sll", MacroPin.from_port(op_dec, "is_sll", m), [MacroPin.from_port(sh_sel, "is_sll", m)]))
    nets.append(MacroNet("is_slt", MacroPin.from_port(op_dec, "is_slt", m), [MacroPin.from_port(cmp_u, "is_slt", m)]))
    nets.append(MacroNet("is_sltu", MacroPin.from_port(op_dec, "is_sltu", m), [MacroPin.from_port(cmp_u, "is_sltu", m)]))

    # The comparator shares the low arithmetic result lane.
    nets.append(MacroNet("cout", MacroPin.from_port(core, "cout", m), [MacroPin.from_port(cmp_u, "cout", m)]))
    nets.append(MacroNet("core_y0", core_y[0], [MacroPin.from_port(cmp_u, "c0", m)]))
    nets.append(MacroNet("c0_eff", MacroPin.from_port(cmp_u, "c0_eff", m), [core_result[0]]))
    for i in range(1, 8):
        nets.append(MacroNet(f"core_y{i}", core_y[i], [core_result[i]]))

    for k, distance in enumerate((1, 2, 4)):
        sh_sels = MacroPin.from_bus(shift, f"sel{distance}", m)
        if distance == 4:
            sh_sels, enable = place_shift_disable(m, sh_sels)
            shift_enable = MacroPin.from_port(op_dec, "is_sh", m)
            if paired_inputs:
                # A repeater prevents the longer route from feeding the decoder's dust output.
                source = shift_enable
                shift_enable = _add_io_repeater(
                    m, source.pos.offset(source.signal_dir), source.signal_dir, "shift_enable",
                )
                m.allow_net_coupling(shift_enable.cell_net, source.cell_net)
            nets.append(MacroNet("is_sh", shift_enable, [enable]))
        nets.append(MacroNet(f"sh{k}_sr", shs_sr[k], [sh_sels[0]]))
        nets.append(MacroNet(f"sh{k}_sl", shs_sl[k], [sh_sels[1]]))

    fill_sinks = [sh0_b[7], *MacroPin.from_bus(shift, "fill2", m), *MacroPin.from_bus(shift, "fill4", m)]
    nets.append(MacroNet("fill", MacroPin.from_port(cmp_u, "fill", m), fill_sinks))

    for i, pin in enumerate(zero_taps):
        nets.append(MacroNet(f"res_{i}", pin, [zr_x[i]]))
    nets.append(MacroNet("zero", MacroPin.from_port(zero_u, "zero", m), [zero_out_pin]))

    reserved = io_keepout(
        input_pins=[(pin.pos, pin.signal_dir) for pin in (*a_in_pins, *b_in_pins, *op_in_pins)],
        output_pins=[(pin.pos, pin.signal_dir) for pin in (*res_out_pins, *a_fanout, zero_out_pin)],
    )
    # The second register-file read row runs immediately below operand A.
    reserved.update(Vec3(x, y, z) for x in range(3, 30) for y in range(16, 21) for z in (-1, 0))
    if paired_inputs:
        reserved.update(Vec3(x, y, -1) for x in range(3, 31) for y in range(14, 32))

    flow_res = run_macro_flow(
        m,
        nets,
        config=MacroFlowConfig.fixed_margin(
            1,
            0,
            0,
            margin_y_bottom=1,
            max_iters=26,
            max_expansions=100_000,
        ),
        keepout=reserved,
    )
    if not flow_res.success:
        raise RuntimeError(f"build_dense_alu(8) 3D macro routing failed: {flow_res}")
    m = flow_res.module

    m.add_bus("a", [p.pos for p in a_in_pins], PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("a_forward", [p.pos for p in a_fanout], PortDirection.OUTPUT, signal_dir=Direction.NORTH)
    m.add_bus("b", [p.pos for p in b_in_pins], PortDirection.INPUT, signal_dir=b_direction)
    m.add_bus("op", [p.pos for p in op_in_pins], PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("result", [p.pos for p in res_out_pins], PortDirection.OUTPUT, signal_dir=Direction.NORTH)
    m.add_port("zero", zero_out_pin.pos, PortDirection.OUTPUT, signal_dir=zero_out_pin.signal_dir)
    return m


def _build_wide_controls() -> tuple[Module, Module]:
    library = build_default_stdcell_library()
    shift = Netlist("sh_sel32")
    amount = shift.add_input("amount", 5)
    [left] = shift.add_input("left", 1)
    select = []
    for i, bit in enumerate(amount):
        select.append(shift.gate("SUB", a=bit, b=left, name=f"right{i}"))
        select.append(shift.gate("AND2", a=bit, b=left, name=f"left{i}"))
    shift.add_output("sel", select)

    zero = Netlist("zero32")
    flags = zero.add_input("flags", 4)
    lo = zero.gate("AND2", a=flags[0], b=flags[1], name="lo")
    hi = zero.gate("AND2", a=flags[2], b=flags[3], name="hi")
    zero.add_output("zero", zero.gate("AND2", a=lo, b=hi, name="all"))
    shift_control = compile_netlist_3d(
        shift, library, box=(11, 9, 9), io_layout="free_4face", tighten=False, optimize_glass=False,
    ).module
    zero_control = compile_netlist_3d(
        zero, library, box=(9, 6, 7), io_layout="free_4face", tighten=False, optimize_glass=False,
    ).module
    return shift_control, zero_control


def _place_wide_result(m: Module, sources: list[MacroPin]) -> tuple[list[MacroPin], list[MacroPin]]:
    outputs, taps = [], []
    for i, source in enumerate(sources):
        net = f"result_bus_{i}"
        for dz in range(1, 5):
            pos = source.pos.offset(Direction.SOUTH, dz)
            m.set_block(pos.down(), Block.glass())
            m.set_block(pos, Block.dust(), net=net)
        output = source.pos.offset(Direction.SOUTH, 5)
        side = Direction.EAST if i % 2 == 0 else Direction.WEST
        tap = source.pos.offset(Direction.SOUTH, 1 + 3 * (i % 2)).offset(side)
        outputs.append(_add_io_repeater(m, output, Direction.SOUTH, net))
        taps.append(_add_io_repeater(m, tap, side, net))
        m.allow_net_coupling(net, source.cell_net)
    return outputs, taps


def _build_wide_dense_alu() -> Module:
    decoder_mod, compare_mod, _, byte_zero_mod = _build_alu_helper_macros()
    shift_control_mod, word_zero_mod = _build_wide_controls()
    m = Module("dense_alu_32")
    core = _place_normalized(m, build_folded_alu_core32(), lo_target=(3, 1, 0), name="core")
    shift = m.place(build_dense_barrel_shifter(32), at=(8, 3, 44), name="barrel")
    dec = _place_normalized(m, decoder_mod, lo_target=(4, 33, 2), name="dec")
    cmp = _place_normalized(m, compare_mod, lo_target=(115, 36, 6), name="cmp")
    shift_control = _place_normalized(m, shift_control_mod, lo_target=(0, 3, 30), name="sh_ctl")

    shift_y = MacroPin.from_bus(shift, "y", m)
    first = shift_y[0].pos
    mux = m.place(build_dense_mux(2, 32), at=(first.x, first.y - 5, first.z + 4), name="data_mux")
    mux_shift = MacroPin.from_bus(mux, "b", m)
    connect_abutted_bus_z(
        m, [p.pos for p in shift_y], [p.pos for p in mux_shift],
        src_nets=[p.cell_net for p in shift_y], dst_nets=[p.cell_net for p in mux_shift],
        net_prefix="shift_to_out",
    )
    result, zero_taps = _place_wide_result(m, MacroPin.from_bus(mux, "y", m))
    # Reduce zero beside and below the output row, where the shifter leaves room.
    byte_zeros = [
        _place_normalized(m, byte_zero_mod, lo_target=(4 + 24 * i, first.y - 14, first.z + 1), name=f"zero{i}")
        for i in range(4)
    ]
    word_zero = _place_normalized(m, word_zero_mod, lo_target=(40, first.y - 22, first.z + 2), name="zero_all")

    def bus(inst: PlacedInstance, name: str) -> list[MacroPin]:
        return MacroPin.from_bus(inst, name, m)

    def port(inst: PlacedInstance, name: str) -> MacroPin:
        return MacroPin.from_port(inst, name, m)

    core_a, core_b, core_y = (bus(core, name) for name in ("a", "b", "y"))
    shift_data = bus(shift, "data")
    shift_amount = bus(shift_control, "amount")
    a = [
        _add_io_repeater(m, pin.pos.offset(Direction.WEST, 2), Direction.EAST, f"ext_a{i}")
        for i, pin in enumerate(core_a)
    ]
    b = [
        _add_io_repeater(m, pin.pos.offset(Direction.WEST, 2), Direction.EAST, f"ext_b{i}")
        if i < len(shift_amount) or i == 31 else pin
        for i, pin in enumerate(core_b)
    ]
    op = [_add_io_repeater(m, Vec3(-1, 33 + 2 * i, 6), Direction.EAST, f"ext_op{i}") for i in range(4)]
    zero = _add_io_repeater(m, Vec3(40, first.y - 20, first.z + 14), Direction.SOUTH, "zero")
    decoder_op = bus(dec, "op")
    arithmetic = bus(mux, "a")
    nets = []
    for i in range(32):
        a_sinks = [core_a[i], shift_data[i]]
        b_sinks = [core_b[i]]
        if i < len(shift_amount):
            b_sinks.append(shift_amount[i])
        if i == 31:
            # The shared comparison control receives the operand sign bits.
            a_sinks.append(port(cmp, "a7"))
            b_sinks.append(port(cmp, "b7"))
        nets.append(MacroNet(f"input_a{i}", a[i], a_sinks))
        if len(b_sinks) > 1:
            nets.append(MacroNet(f"input_b{i}", b[i], b_sinks))
        if i:
            nets.append(MacroNet(f"arith{i}", core_y[i], [arithmetic[i]]))
    for i, pin in enumerate(op):
        sinks = [decoder_op[i]]
        if i == 3:
            sinks.append(port(cmp, "is_sra"))
        nets.append(MacroNet(f"op{i}", pin, sinks))
    for name in ("is_sub", "nen_sum", "nen_p", "nen_g"):
        nets.append(MacroNet(name, port(dec, name), [port(core, name)]))
    for name in ("is_slt", "is_sltu"):
        nets.append(MacroNet(name, port(dec, name), [port(cmp, name)]))
    nets.extend((
        MacroNet("is_sh", port(dec, "is_sh"), [port(mux, "sel")]),
        MacroNet("is_sll", port(dec, "is_sll"), [port(shift_control, "left")]),
        MacroNet("fill", port(cmp, "fill"), bus(shift, "fill")),
        MacroNet("carry", port(core, "cout"), [port(cmp, "cout")]),
        MacroNet("core_y0", core_y[0], [port(cmp, "c0")]),
        MacroNet("arith0", port(cmp, "c0_eff"), [arithmetic[0]]),
        MacroNet("zero", port(word_zero, "zero"), [zero]),
    ))
    for i, (src, dst) in enumerate(zip(bus(shift_control, "sel"), bus(shift, "sel"), strict=True)):
        nets.append(MacroNet(f"shsel{i}", src, [dst]))
    zero_flags = bus(word_zero, "flags")
    for i, byte_zero in enumerate(byte_zeros):
        nets.append(MacroNet(f"zero_group{i}", port(byte_zero, "zero"), [zero_flags[i]]))
        for bit, sink in enumerate(bus(byte_zero, "x"), start=8 * i):
            nets.append(MacroNet(f"result{bit}", zero_taps[bit], [sink]))

    keepout = io_keepout(
        input_pins=[(pin.pos, pin.signal_dir) for pin in (*a, *b, *op)],
        output_pins=[(pin.pos, pin.signal_dir) for pin in (*result, zero)],
    )
    routed = run_macro_flow(
        m, nets, keepout=keepout,
        config=MacroFlowConfig.fixed_margin(3, 3, 3, margin_y_bottom=3, max_iters=44, max_expansions=200_000),
    )
    if not routed.success:
        raise RuntimeError(f"build_dense_alu(32) 3D macro routing failed: {routed}")

    m = routed.module
    for name, pins, direction in (
        ("a", a, PortDirection.INPUT), ("b", b, PortDirection.INPUT),
        ("op", op, PortDirection.INPUT), ("result", result, PortDirection.OUTPUT),
    ):
        m.add_bus(name, [pin.pos for pin in pins], direction, signal_dir=pins[0].signal_dir)
    m.add_port("zero", zero.pos, PortDirection.OUTPUT, signal_dir=zero.signal_dir)
    return m


__all__ = ["build_dense_alu"]
