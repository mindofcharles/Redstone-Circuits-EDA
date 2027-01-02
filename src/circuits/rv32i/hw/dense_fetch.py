"""Dense 3D RV32I fetch and PC stage (IROM + IR_latch + PC + PC+4 + PC+imm + NextPC mux)."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from circuits.lib.arithmetic.folded_adder import build_folded_incrementer
from circuits.lib.memory.dense_binary_latch import build_dense_binary_latch
from circuits.lib.mux import build_dense_mux
from circuits.lib.mux.latched_mux import build_latched_writeback_mux
from circuits.lib.tech import DEFAULT_TECH, CircuitTech
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import Module, PlacedInstance, PortDirection
from rsceda.hdl.routing import route_straight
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


def _build_pc_register(tech: CircuitTech) -> Module:
    """Wrap a 32-bit reset register with bit-31 inverters so reset yields ``0x80000000``."""
    m = Module("rv32i_pc_reg_80000000")
    reg = m.place(tech.register(32, has_reset=True), name="reg")

    d_pins = list(MacroPin.from_bus(reg, "d", m))
    q_pins = list(MacroPin.from_bus(reg, "q", m))

    # Invert d[31] (top-east North input) inline so internal bit 31 = ~pc[31].
    p_d31 = d_pins[31]
    d31 = p_d31.pos
    m.set_block(d31.offset(Direction.NORTH, 4).down(), Block.glass())
    m.set_block(d31.offset(Direction.NORTH, 4), Block.repeater(Direction.SOUTH, delay=1), net="pc_d31_in")
    m.set_block(d31.offset(Direction.NORTH, 3), Block.solid(), net="pc_d31_in")
    m.set_block(d31.offset(Direction.NORTH, 2), Block.torch(Direction.NORTH), net="pc_d31_inv")
    m.set_block(d31.offset(Direction.NORTH, 1).down(), Block.glass())
    m.set_block(d31.offset(Direction.NORTH, 1), Block.repeater(Direction.SOUTH, delay=1), net="pc_d31_inv")
    if p_d31.cell_net is not None:
        m.allow_net_coupling("pc_d31_inv", p_d31.cell_net)
    d_pins[31] = MacroPin(d31.offset(Direction.NORTH, 4), Direction.SOUTH, "pc_d31_in")

    # Invert q[31] (top-east South output) inline so power-on / reset q=0 reads as 0x80000000.
    p_q31 = q_pins[31]
    q31 = p_q31.pos
    m.set_block(q31.offset(Direction.SOUTH, 1), Block.solid(), net="pc_q31_raw")
    if p_q31.cell_net is not None:
        m.allow_net_coupling(p_q31.cell_net, "pc_q31_raw")
    m.set_block(q31.offset(Direction.SOUTH, 2), Block.torch(Direction.NORTH), net="pc_q31_inv")
    m.set_block(q31.offset(Direction.SOUTH, 3).down(), Block.glass())
    m.set_block(q31.offset(Direction.SOUTH, 3), Block.repeater(Direction.SOUTH, delay=1), net="pc_q31_inv")
    q_pins[31] = MacroPin(q31.offset(Direction.SOUTH, 3), Direction.SOUTH, "pc_q31_inv")

    m.add_bus("d", [p.pos for p in d_pins], PortDirection.INPUT, signal_dirs=[p.signal_dir for p in d_pins])
    m.add_bus("q", [p.pos for p in q_pins], PortDirection.OUTPUT, signal_dirs=[p.signal_dir for p in q_pins])
    for name in ("clk", "we", "rst"):
        port = reg.port(name)
        m.add_port(name, port.pos, port.direction, signal_dir=port.signal_dir)
    return m


def _build_locked_irom(padded_text: tuple[int, ...], tech: CircuitTech) -> Module:
    """Pair the 32-bit dense Instruction ROM with its 32-bit active-high-lock IR latch."""
    irom_u = tech.rom(padded_text, 32)
    latch_u = build_dense_binary_latch(32, expose_locked=True)

    m = Module(f"rv32i_locked_irom_{len(padded_text)}")
    irom = _place_norm(m, irom_u, (0, 0, 0), "irom")
    irom_lo, irom_hi = irom.bounds()
    data_pins = MacroPin.from_bus(irom, "data", m)
    y_data = data_pins[0].pos.y
    latch_b = latch_u.bounds()
    assert latch_b is not None
    latch_h = latch_b[1].y - latch_b[0].y + 1
    latch_w = latch_b[1].x - latch_b[0].x + 1
    lx = irom_lo.x + max(0, (irom_hi.x - irom_lo.x + 1 - latch_w) // 2)
    ly = max(0, y_data - latch_h + 4)
    ir = _place_norm(m, latch_u, (lx, ly, irom_hi.z + 10), "ir_latch")

    ir_d = MacroPin.from_bus(ir, "d", m)
    nets = [MacroNet(f"ir_d_{b}", data_pins[b], [ir_d[b]]) for b in range(32)]

    addr_pins = MacroPin.from_bus(irom, "addr", m)
    inst_pins = MacroPin.from_bus(ir, "q", m)
    lock_pin = MacroPin.from_port(ir, "lock", m)
    locked_pin = MacroPin.from_port(ir, "locked", m)

    keepout = io_keepout(
        input_pins=[(p.pos, p.signal_dir) for p in (*addr_pins, lock_pin)],
        output_pins=[(p.pos, p.signal_dir) for p in (*inst_pins, locked_pin)],
    )
    flow = run_macro_flow(
        m,
        nets,
        keepout=keepout,
        config=MacroFlowConfig.fast(
            margin_schedule=((3, 3, 3, 2), (5, 4, 5, 3)),
            max_iters=45,
            max_expansions=140_000,
        ),
    )
    if not flow.success:
        raise RuntimeError(f"RV32I locked IROM routing failed: {flow}")

    routed = flow.module
    routed.add_bus("addr", [p.pos for p in addr_pins], PortDirection.INPUT, signal_dirs=[p.signal_dir for p in addr_pins])
    routed.add_port("clk", lock_pin.pos, PortDirection.INPUT, signal_dir=lock_pin.signal_dir)
    routed.add_bus("inst", [p.pos for p in inst_pins], PortDirection.OUTPUT, signal_dirs=[p.signal_dir for p in inst_pins])
    routed.add_port("ir_locked", locked_pin.pos, PortDirection.OUTPUT, signal_dir=locked_pin.signal_dir)
    return routed


def _raise_jalr_inputs(m: Module, pins: list[MacroPin]) -> list[MacroPin]:
    """Extend external JALR inputs North and up one layer so ``npc_mux.b`` stays clear."""
    raised: list[MacroPin] = []
    for bit, pin in enumerate(pins):
        lane = f"jalr_panel_{bit}"
        for step in range(1, 7):
            pos = pin.pos.offset(Direction.NORTH, step).up(int(step >= 4))
            support = Block.solid() if step == 4 else Block.glass()
            m.set_block(pos.down(), support, net=lane if support.is_conductor else None)
            block = Block.repeater(Direction.SOUTH) if step in (1, 6) else Block.dust()
            m.set_block(pos, block, net=lane)
        if pin.cell_net is not None:
            m.allow_net_coupling(lane, pin.cell_net)
        raised.append(MacroPin(pos, Direction.SOUTH, lane))
    return raised


def _build_pc_datapath(tech: CircuitTech) -> Module:
    """Build the program-independent PC datapath (NextPC mux, PC reg, PC+4, PC+imm)."""
    npc_u = build_latched_writeback_mux(build_dense_mux(3, 32, strict_select=True))
    assert npc_u is not None
    pc_u = _build_pc_register(tech)
    add_u = tech.adder(32)
    inc_u = build_folded_incrementer(30)

    m = Module("rv32i_pc_datapath")
    npc = _place_norm(m, npc_u, (0, 0, 0), "npc_mux")
    pcimm = _place_norm(m, add_u, (0, 17, 2), "pcimm_add")
    pc = _place_norm(m, pc_u, (24, 0, 20), "pc")
    pc4 = _place_norm(m, inc_u, (66, 0, 22), "pc4_inc")

    npc_a = MacroPin.from_bus(npc, "a", m)
    npc_b = MacroPin.from_bus(npc, "b", m)
    npc_c = MacroPin.from_bus(npc, "c", m)
    npc_y = MacroPin.from_bus(npc, "y", m)
    pc_d = MacroPin.from_bus(pc, "d", m)
    pc_q = MacroPin.from_bus(pc, "q", m)
    add_a = MacroPin.from_bus(pcimm, "a", m)
    add_b = MacroPin.from_bus(pcimm, "b", m)
    add_s = MacroPin.from_bus(pcimm, "sum", m)
    inc_a = MacroPin.from_bus(pc4, "a", m)
    inc_s = MacroPin.from_bus(pc4, "sum", m)

    # Clean pitch-2 output panels on the South face for external pc and pc_plus4.
    z_out = pc.bounds()[1].z + 8
    pc_out: list[MacroPin] = []
    pc4_out: list[MacroPin] = []
    for b in range(32):
        px = 12 + 2 * b
        pnet, p4net = f"pc_out_{b}", f"pc4_out_{b}"
        m.set_block((px, 0, z_out), Block.glass())
        m.set_block((px, 1, z_out), Block.repeater(Direction.SOUTH, delay=1), net=pnet)
        pc_out.append(MacroPin(Vec3(px, 1, z_out), Direction.SOUTH, pnet))
        m.set_block((px, 4, z_out), Block.glass())
        m.set_block((px, 5, z_out), Block.repeater(Direction.SOUTH, delay=1), net=p4net)
        pc4_out.append(MacroPin(Vec3(px, 5, z_out), Direction.SOUTH, p4net))

    nets: list[MacroNet] = []
    for b in range(32):
        nets.append(MacroNet(f"npc_d_{b}", npc_y[b], [pc_d[b]]))
        nets.append(MacroNet(f"pcimm_{b}", add_s[b], [npc_b[b]]))
        pc_sinks = [add_a[b], pc_out[b]]
        if b < 2:
            pc_sinks.extend((npc_a[b], pc4_out[b]))
        else:
            pc_sinks.append(inc_a[b - 2])
        nets.append(MacroNet(f"pc_{b}", pc_q[b], pc_sinks))
    for i in range(30):
        nets.append(MacroNet(f"pc4_{i + 2}", inc_s[i], [npc_a[i + 2], pc4_out[i + 2]]))

    npc_sel = MacroPin.from_bus(npc, "sel", m)
    jalr_pins = _raise_jalr_inputs(m, npc_c[1:])
    npc_lock = MacroPin.from_port(npc, "lock", m)
    npc_commit = MacroPin.from_port(npc, "commit", m)
    pc_clk = MacroPin.from_port(pc, "clk", m)
    pc_we = MacroPin.from_port(pc, "we", m)
    pc_rst = MacroPin.from_port(pc, "rst", m)

    in_pins = [*add_b, *jalr_pins, *npc_sel, npc_lock, pc_clk, pc_we, pc_rst]
    out_pins = [*pc_out, *pc4_out, npc_commit]
    keepout = io_keepout(
        input_pins=[(p.pos, p.signal_dir) for p in in_pins],
        output_pins=[(p.pos, p.signal_dir) for p in out_pins],
    )
    # Keep South of the pc/pc_plus4 output panels clear so parent stages can tap straight South.
    b_lo, b_hi = m.bounds()  # type: ignore[misc]
    keepout.update(
        Vec3(x, y, z)
        for x in range(b_lo.x - 6, b_hi.x + 7)
        for y in range(b_lo.y - 4, b_hi.y + 6)
        for z in range(z_out + 1, z_out + 7)
    )
    flow = run_macro_flow(
        m,
        nets,
        keepout=keepout,
        config=MacroFlowConfig.fast(
            margin_schedule=((4, 4, 4, 3), (6, 5, 6, 4)),
            max_iters=60,
            max_expansions=220_000,
        ),
    )
    if not flow.success:
        raise RuntimeError(f"RV32I PC datapath routing failed: {flow}")

    routed = flow.module
    routed.add_bus("imm", [p.pos for p in add_b], PortDirection.INPUT, signal_dirs=[p.signal_dir for p in add_b])
    routed.add_bus("jalr_target", [p.pos for p in jalr_pins], PortDirection.INPUT, signal_dirs=[p.signal_dir for p in jalr_pins])
    routed.add_bus("npc_sel", [p.pos for p in npc_sel], PortDirection.INPUT, signal_dirs=[p.signal_dir for p in npc_sel])
    routed.add_port("npc_lock", npc_lock.pos, PortDirection.INPUT, signal_dir=npc_lock.signal_dir)
    routed.add_port("commit_clk", pc_clk.pos, PortDirection.INPUT, signal_dir=pc_clk.signal_dir)
    routed.add_port("pc_we", pc_we.pos, PortDirection.INPUT, signal_dir=pc_we.signal_dir)
    routed.add_port("rst", pc_rst.pos, PortDirection.INPUT, signal_dir=pc_rst.signal_dir)
    routed.add_bus("pc", [p.pos for p in pc_out], PortDirection.OUTPUT, signal_dirs=[p.signal_dir for p in pc_out])
    routed.add_bus("pc_plus4", [p.pos for p in pc4_out], PortDirection.OUTPUT, signal_dirs=[p.signal_dir for p in pc4_out])
    routed.add_port("npc_locked", npc_commit.pos, PortDirection.OUTPUT, signal_dir=npc_commit.signal_dir)
    return routed


@lru_cache(maxsize=1)
def _build_default_pc_datapath() -> Module:
    return _build_pc_datapath(DEFAULT_TECH)


def build_rv32i_dense_fetch(
    text_words: Sequence[int],
    *,
    rom_words: int | None = None,
    tech: CircuitTech | None = None,
) -> Module:
    """Build the dense 3D RV32I fetch and PC stage.

    Resets ``pc`` to ``0x80000000`` on power-on and synchronous ``rst = 1``.
    Raising ``clk`` locks ``ir_latch`` first and then locks ``npc_mux`` via a
    torch-free repeater chain before asserting ``npc_locked``. Raising
    ``commit_clk`` updates ``pc`` (when ``pc_we = 1`` or ``rst = 1``).

    Inputs:
    - ``clk`` (1-bit): locks ``ir_latch`` then ``npc_mux``
    - ``commit_clk`` (1-bit): rising-edge clock for ``pc``
    - ``rst`` (1-bit): synchronous reset to ``0x80000000``
    - ``pc_we`` (1-bit): write enable for ``pc``
    - ``npc_sel`` (2-bit): ``0 = pc+4``, ``1 = pc+imm``, ``2 = {jalr_target, 1'b0}``
    - ``imm`` (32-bit): immediate operand for ``pc + imm``
    - ``jalr_target`` (31-bit): ALU result bits ``31:1`` for JALR

    Outputs:
    - ``inst`` (32-bit): locked instruction word from IROM
    - ``pc`` (32-bit): current program counter
    - ``pc_plus4`` (32-bit): ``pc + 4`` link value
    - ``npc_locked`` (1-bit): asserted after both ``ir_latch`` and ``npc_mux`` lock
    """
    if not text_words:
        raise ValueError("text_words must contain at least one 32-bit instruction")
    eff_rom_words = 2
    while eff_rom_words < len(text_words):
        eff_rom_words <<= 1
    if rom_words is not None:
        if rom_words < len(text_words) or (rom_words & (rom_words - 1)) != 0:
            raise ValueError("rom_words must be a power of two >= len(text_words)")
        eff_rom_words = rom_words
    padded = tuple([w & 0xFFFFFFFF for w in text_words] + [0] * (eff_rom_words - len(text_words)))
    rom_ab = eff_rom_words.bit_length() - 1
    active_tech = DEFAULT_TECH if tech is None else tech

    pc_dp_u = _build_default_pc_datapath() if active_tech is DEFAULT_TECH else _build_pc_datapath(active_tech)
    irom_u = _build_locked_irom(padded, active_tech)

    m = Module(f"rv32i_dense_fetch_rom{eff_rom_words}")
    irom = _place_norm(m, irom_u, (0, 0, 0), "locked_irom")
    _, irom_hi = irom.bounds()
    pc_b = pc_dp_u.bounds()
    assert pc_b is not None
    pc_d = pc_b[1].z - pc_b[0].z + 1
    pc_z = max(0, irom_hi.z + 1 - pc_d)
    pc_dp = _place_norm(m, pc_dp_u, (irom_hi.x + 8, 0, pc_z), "pc_dp")

    pc_src = MacroPin.from_bus(pc_dp, "pc", m)
    pc4_src = MacroPin.from_bus(pc_dp, "pc_plus4", m)
    irom_addr = MacroPin.from_bus(irom, "addr", m)

    # Extend both PC and PC+4 output rows 5 blocks South so bits 2..2+rom_ab-1 branch
    # cleanly to IROM while keeping pc_plus4 flush with pc on the South face of fetch.
    pc_ext: list[MacroPin] = []
    pc4_ext: list[MacroPin] = []
    nets: list[MacroNet] = []
    for b, src in enumerate(pc_src):
        pnet = f"pc_ext_{b}"
        end_pos = src.pos.offset(Direction.SOUTH, 5)
        m.set_block(end_pos.down(), Block.glass())
        m.set_block(end_pos, Block.repeater(Direction.SOUTH, delay=1), net=pnet)
        ext_pin = MacroPin(end_pos, Direction.SOUTH, pnet)
        pc_ext.append(ext_pin)
        if 2 <= b < 2 + rom_ab:
            nets.append(MacroNet(f"irom_addr_{b - 2}", src, [irom_addr[b - 2], ext_pin]))
        else:
            route_straight(m, src.pos.offset(Direction.SOUTH), Direction.SOUTH, 3, support=Block.glass(), net=pnet)
            if src.cell_net is not None:
                m.allow_net_coupling(src.cell_net, pnet)

    for b, src in enumerate(pc4_src):
        p4net = f"pc4_ext_{b}"
        end_pos = src.pos.offset(Direction.SOUTH, 5)
        route_straight(m, src.pos.offset(Direction.SOUTH), Direction.SOUTH, 3, support=Block.glass(), net=p4net)
        m.set_block(end_pos.down(), Block.glass())
        m.set_block(end_pos, Block.repeater(Direction.SOUTH, delay=1), net=p4net)
        if src.cell_net is not None:
            m.allow_net_coupling(src.cell_net, p4net)
        pc4_ext.append(MacroPin(end_pos, Direction.SOUTH, p4net))

    # Torch-free lock daisy-chain: ir_latch.ir_locked -> npc_mux.lock.
    nets.append(
        MacroNet(
            "ir_to_npc_lock",
            MacroPin.from_port(irom, "ir_locked", m),
            [MacroPin.from_port(pc_dp, "npc_lock", m)],
            allow_torch_vias=False,
        )
    )

    in_ports = (
        ("clk", MacroPin.from_port(irom, "clk", m)),
        ("commit_clk", MacroPin.from_port(pc_dp, "commit_clk", m)),
        ("rst", MacroPin.from_port(pc_dp, "rst", m)),
        ("pc_we", MacroPin.from_port(pc_dp, "pc_we", m)),
    )
    out_ports = (("npc_locked", MacroPin.from_port(pc_dp, "npc_locked", m)),)
    in_buses = (
        ("npc_sel", MacroPin.from_bus(pc_dp, "npc_sel", m)),
        ("imm", MacroPin.from_bus(pc_dp, "imm", m)),
        ("jalr_target", MacroPin.from_bus(pc_dp, "jalr_target", m)),
    )
    out_buses = (
        ("inst", MacroPin.from_bus(irom, "inst", m)),
        ("pc", pc_ext),
        ("pc_plus4", pc4_ext),
    )

    keepout = io_keepout(
        input_pins=[(p.pos, p.signal_dir) for _, p in in_ports]
        + [(p.pos, p.signal_dir) for _, bs in in_buses for p in bs],
        output_pins=[(p.pos, p.signal_dir) for _, p in out_ports]
        + [(p.pos, p.signal_dir) for _, bs in out_buses for p in bs],
    )
    flow = run_macro_flow(
        m,
        nets,
        keepout=keepout,
        config=MacroFlowConfig.fast(
            margin_schedule=((3, 3, 3, 2), (5, 4, 5, 3)),
            max_iters=45,
            max_expansions=150_000,
        ),
    )
    if not flow.success:
        raise RuntimeError(f"RV32I dense fetch routing failed: {flow}")

    routed = flow.module
    for name, pin in in_ports:
        routed.add_port(name, pin.pos, PortDirection.INPUT, signal_dir=pin.signal_dir)
    for name, pin in out_ports:
        routed.add_port(name, pin.pos, PortDirection.OUTPUT, signal_dir=pin.signal_dir)
    for name, pins in in_buses:
        routed.add_bus(name, [p.pos for p in pins], PortDirection.INPUT, signal_dirs=[p.signal_dir for p in pins])
    for name, pins in out_buses:
        routed.add_bus(name, [p.pos for p in pins], PortDirection.OUTPUT, signal_dirs=[p.signal_dir for p in pins])
    return routed


__all__ = ["build_rv32i_dense_fetch"]
