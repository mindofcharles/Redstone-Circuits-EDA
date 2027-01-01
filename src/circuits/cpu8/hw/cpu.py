"""Macro-routed RedCore-8 CPU with vertically stacked binary memory and configurable density."""

from __future__ import annotations

from dataclasses import replace

from circuits.cpu8.hw.context import Cpu8LayoutInfo, Cpu8Parts
from circuits.cpu8.hw.control import (
    CTRL_ROM_WORDS,
    _B_ALUB_SEL0,
    _B_ALUB_SEL1,
    _B_ALU_OP3,
    _B_HALTED,
    _B_IS_ALU,
    _B_IS_BEQ,
    _B_IS_BGE,
    _B_IS_BLT_U,
    _B_IS_BNE,
    _B_IS_JALR,
    _B_NPC_SEL1,
    _B_OP0_FORCE,
    _B_OP1_FORCE,
    _B_PC_WE,
    _B_RAW_OUT,
    _B_RAW_RAM,
    _B_RAW_RF,
    _B_WB_SEL0,
    _B_WB_SEL1,
    _CTRL_ROM_WIDTH,
    _build_ctrl_gate_macros,
)
from circuits.cpu8.hw.datapath_routing import (
    compact_datapath_flow, extend_write_addresses, general_datapath_flow, place_datapath_alu, prewire_sign_extensions,
)
from circuits.cpu8.hw.operand_routing import build_operand_nets, place_operand_mux
from circuits.cpu8.hw.placement import add_terminal_repeater, place_normalized, place_stacked_above
from circuits.cpu8.hw.result_routing import place_result_selector, prewire_result_paths
from circuits.cpu8.hw.writeback import (
    build_latched_writeback_mux,
    place_ram_writeback,
    place_writeback_return,
    tap_instruction_lock,
)
from circuits.cpu8.hw.writeback_link import place_writeback_link
from circuits.lib.arithmetic.dense_alu import build_dense_alu
from circuits.lib.arithmetic.dense_incrementer import build_dense_incrementer
from circuits.lib.memory.dense_binary_rom import build_dense_binary_rom
from circuits.lib.mux.dense_mux import build_dense_mux
from circuits.lib.tech import DEFAULT_TECH, CircuitTech
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.crosstalk import CrosstalkError
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import CollisionError, Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3


class _LayoutRoutingError(RuntimeError):
    """A candidate physical layout did not fit or route."""


def build_cpu8(
    program: list[int] | tuple[int, ...],
    *,
    ram_words: int = 16,
    rom_words: int | None = None,
    density: str = "dense",
    tech: CircuitTech | None = None,
    flow: MacroFlowConfig | None = None,
) -> tuple[Module, Cpu8LayoutInfo]:
    """Build the 3D macro-routed RedCore-8 CPU with configurable density.

    Parameters
    ----------
    density:
        ``"dense"`` (default) packs subsystems tightly; ``"spacious"``
        widens inter-module aisles and routing margins for visual inspection in Minecraft.
    tech:
        Optional ``CircuitTech`` factory (defaults to ``DenseTech()``) allowing single-part
        overrides via ``with_overrides(...)``.
    flow:
        Optional ``MacroFlowConfig`` overriding routing margins, iterations, or passes.

    External ports:
    - Inputs: ``clk`` and ``rst`` (WEST at ``y = 0``)
    - Outputs: ``pc`` (8-bit SOUTH), ``io_out`` (8-bit SOUTH), ``halted`` (1-bit SOUTH)
    """
    if not program:
        raise ValueError("program must contain at least one 16-bit instruction")
    if not 2 <= ram_words <= 256 or (ram_words & (ram_words - 1)) != 0:
        raise ValueError("ram_words must be a power of two from 2 to 256")
    if density not in ("dense", "spacious"):
        raise ValueError(f"Unsupported density {density!r} (expected 'dense' or 'spacious')")

    eff_rom_words = 2
    while eff_rom_words < len(program):
        eff_rom_words <<= 1
    if rom_words is not None:
        if rom_words < max(2, len(program)) or (rom_words & (rom_words - 1)) != 0:
            raise ValueError("rom_words must be a power of two >= max(2, len(program))")
        eff_rom_words = rom_words
    if eff_rom_words > 256:
        raise ValueError("RedCore-8 supports at most 256 instructions")

    padded_prog = [w & 0xFFFF for w in program] + [0] * (eff_rom_words - len(program))
    active_tech = DEFAULT_TECH if tech is None else tech
    we_unit, br_unit = _build_ctrl_gate_macros()
    parts = Cpu8Parts(
        rom=active_tech.rom(padded_prog, 16),
        ram=active_tech.ram(ram_words, 8),
        rf=active_tech.regfile(8, 8, zero_reg=True),
        control_rom=build_dense_binary_rom(CTRL_ROM_WORDS, _CTRL_ROM_WIDTH),
        write_control=we_unit,
        branch_control=br_unit,
        alu=active_tech.alu(8),
        adder=active_tech.adder(8),
        mux3=active_tech.mux(3, 8),
        mux4=active_tech.mux(4, 8),
        register=active_tech.register(8, has_reset=True),
        instruction_latch=active_tech.latch(16),
        writeback_latch=active_tech.latch(8),
    )
    if density == "dense" and eff_rom_words == ram_words == 16 and active_tech == DEFAULT_TECH:
        # Raise the RAM input row so the output latch can sit lower.
        latched_wb = build_latched_writeback_mux(build_dense_mux(4, 8, input_order=(0, 2, 1, 3)))
        if latched_wb is not None:
            for return_style in ("paired_results", "paired_operands", "paired", "folded", "routed"):
                try:
                    candidate = parts
                    if return_style in ("paired_results", "paired_operands"):
                        candidate = replace(parts, alu=build_dense_alu(8, paired_inputs=True))
                    return _assemble_cpu8(
                        candidate, eff_rom_words, ram_words, density, flow, latched_wb=latched_wb, return_style=return_style
                    )
                except (CollisionError, CrosstalkError, _LayoutRoutingError):
                    continue
    return _assemble_cpu8(parts, eff_rom_words, ram_words, density, flow)


def _assemble_cpu8(
    parts: Cpu8Parts,
    eff_rom_words: int,
    ram_words: int,
    density: str,
    flow: MacroFlowConfig | None,
    *,
    latched_wb: Module | None = None,
    return_style: str = "routed",
) -> tuple[Module, Cpu8LayoutInfo]:
    folded = return_style != "routed"
    paired_results = return_style == "paired_results"
    paired_operands = paired_results or return_style == "paired_operands"
    paired = paired_operands or return_style == "paired"
    rom_ab = eff_rom_words.bit_length() - 1
    ram_ab = ram_words.bit_length() - 1

    is_spacious = density == "spacious"
    slab_gap = 6 if is_spacious else 3
    side_gap = 5 if is_spacious else (3 if latched_wb is None else 2)
    reg_gap = 6 if is_spacious else 4
    vert_gap = 5 if is_spacious else 4
    latch_v_gap = 6 if is_spacious else 5
    mux_v_gap = 5 if is_spacious else 3
    mux_z_gap = 7 if is_spacious else 5

    m = Module(f"redcore8_{density}_rom{eff_rom_words}_ram{ram_words}")

    ctrl_inst = place_normalized(m, parts.control_rom, (0, 0, 0), "ctrl_rom")
    _, ctrl_hi = ctrl_inst.bounds()
    z_rom = ctrl_hi.z + slab_gap
    rom_inst = place_normalized(m, parts.rom, (0, 0, z_rom), "rom")
    rom_lo, rom_hi = rom_inst.bounds()
    latch_x = rom_hi.x + side_gap
    ir_inst = place_normalized(m, parts.instruction_latch, (latch_x, 2, rom_lo.z + 1), "ir_latch")
    _, ir_hi = ir_inst.bounds()
    if latched_wb is None:
        wd_inst = place_normalized(
            m, parts.writeback_latch, (latch_x, ir_hi.y + latch_v_gap, rom_lo.z + 1), "rf_wd_latch"
        )

    # Short ROMs (<= 8 words) exit data at y <= 22, directly facing out_reg (y = 14..23);
    # add 2 blocks of Z clearance so rom_data pins never collide with out_reg's north inputs.
    z_s2 = rom_hi.z + slab_gap + (2 if (not is_spacious and rom_hi.y <= 24) else 0)
    ram_inst = place_normalized(m, parts.ram, (0, 0, z_s2), "ram")
    _, ram_hi = ram_inst.bounds()
    ram_is_wide = (ram_hi.z - z_s2 + 1) > 10
    reg_x = ram_hi.x + reg_gap
    pc_inst = place_normalized(m, parts.register, (reg_x, 1, z_s2), "pc")
    _, pc_hi = pc_inst.bounds()
    out_inst = place_normalized(m, parts.register, (reg_x, pc_hi.y + vert_gap, z_s2), "out_reg")
    _, out_hi = out_inst.bounds()
    we_inst = place_normalized(m, parts.write_control, (reg_x + 1, out_hi.y + vert_gap, z_s2), "ctrl_we")
    _, we_hi = we_inst.bounds()

    rom_is_banked = (rom_hi.z - rom_lo.z + 1) > 10
    address_clearance = (2 if rom_is_banked or ram_words < 16 else 0) if not is_spacious else 0
    z_s3 = (
        max(ram_hi.z + slab_gap, pc_hi.z + (slab_gap if is_spacious else 1), out_hi.z + 1, we_hi.z + 1)
        + address_clearance
    )
    rf_inst = place_normalized(m, parts.rf, (0, 0, z_s3 + int(folded)), "rf")
    _, rf_hi = rf_inst.bounds()
    y_mux_bot = rf_hi.y + mux_v_gap
    mux_bounds = parts.mux4.bounds()
    assert mux_bounds is not None
    mux_lo, mux_hi = mux_bounds
    lower_mux_top = y_mux_bot + mux_hi.y - mux_lo.y
    lower_mux_south = z_s3 + mux_hi.z - mux_lo.z
    if latched_wb is None:
        wb_inst = place_normalized(m, parts.mux4, (0, y_mux_bot, z_s3), "wb_mux4")
    else:
        wb_inst = place_ram_writeback(m, ram_inst, latched_wb, gap=4)
        if wb_inst is None:
            raise _LayoutRoutingError("RAM and writeback mux pin rows do not match")
        wd_inst = wb_inst

    npc_z = lower_mux_south + (1 if paired_operands else mux_z_gap)
    if paired_results:
        npc_inst = place_result_selector(m, parts.mux4, rf_inst)
    else:
        npc_inst = place_normalized(m, parts.mux4, (0, y_mux_bot, npc_z), "npc_mux4")
    _, npc_hi = npc_inst.bounds()
    if paired_operands:
        alub_inst = place_operand_mux(m, parts.mux3, rf_inst)
    elif latched_wb is None:
        alub_inst = place_stacked_above(
            m, parts.mux3, 0, lower_mux_top, z_s3, "alub_mux3", min_gap=3 if is_spacious else 0
        )
    else:
        alub_inst = place_normalized(m, parts.mux3, (0, rf_hi.y + 1, z_s3), "alub_mux3")

    pc1_inst = place_normalized(
        m,
        parts.adder if latched_wb is None else build_dense_incrementer(8),
        (rf_hi.x + (4 if is_spacious else 2 + int(paired_results)), 1, z_s3 + 5),
        "pc1_add",
        rot_cw=3,
        mirror_z=not paired_results,
    )
    _, pc1_hi = pc1_inst.bounds()
    br_y = max(pc1_hi.y + (3 if is_spacious else 2), lower_mux_top - 1)
    br_x = rf_hi.x + (2 if paired_results else (3 if is_spacious else 1))
    br_z = lower_mux_south + (-5 if paired_results else (3 if is_spacious else 2) - 2 * int(paired))
    br_inst = place_normalized(
        m,
        parts.branch_control,
        (br_x, br_y, br_z),
        "ctrl_br",
    )
    _, br_hi = br_inst.bounds()
    alu_bounds = parts.alu.bounds()
    assert alu_bounds is not None
    alu_lo, alu_hi = alu_bounds
    alu_width = alu_hi.x - alu_lo.x + 1
    branch_x = max(pc1_hi.x + (2 if is_spacious else 1), alu_width + (3 if is_spacious else 2))
    z_pcbr = max(pc1_hi.z + (1 if is_spacious else -1), npc_hi.z + (5 if is_spacious else 4))
    branch_pos = (rf_hi.x + 6, 1, rf_hi.z - 5) if paired_results else (branch_x, 1, z_pcbr)
    pcbr_inst = place_normalized(m, parts.adder, branch_pos, "pcbr_add", rot_cw=1, mirror_z=paired_results)
    if latched_wb is None:
        pc1_cin = MacroPin.from_port(pc1_inst, "cin", m)
        m.set_block(pc1_cin.pos.offset(pc1_cin.signal_dir.opposite), Block.redstone_block(), net="pc1_one")
        if pc1_cin.cell_net is not None:
            m.allow_net_coupling("pc1_one", pc1_cin.cell_net)
    z_s4 = max(
        rf_hi.z + slab_gap - int(folded) - int(paired),
        npc_hi.z + (1 if paired_results else slab_gap),
        br_hi.z + (slab_gap if is_spacious else 2),
    )
    alu_inst = place_datapath_alu(m, parts.alu, rf_inst, z_s4)
    has_read_face = "a_forward" in alu_inst.buses
    return_inst = place_writeback_return(m, rf_inst, height=18) if folded else None

    cur_bounds = m.bounds()
    assert cur_bounds is not None
    _, cur_hi = cur_bounds
    panel_x = pc_hi.x if latched_wb is not None else cur_hi.x
    clk_ext = add_terminal_repeater(m, Vec3(panel_x + 1, 0, rom_lo.z + 1), Direction.WEST, "bp_clk")
    rst_ext = add_terminal_repeater(m, Vec3(panel_x + 1, 0, z_s2 + 1), Direction.WEST, "bp_rst")

    pc_q: list[MacroPin] = []
    pc_out_pins: list[MacroPin] = []
    for i, q in enumerate(MacroPin.from_bus(pc_inst, "q", m)):
        junction = q.pos.offset(Direction.SOUTH)
        tap_net = f"pc_tap_{i}"
        m.set_block(junction, Block.solid(), net=tap_net)
        if q.cell_net:
            m.allow_net_coupling(q.cell_net, tap_net)
        data = add_terminal_repeater(m, junction.offset(Direction.EAST), Direction.EAST, f"pc_data_{i}")
        m.allow_net_coupling(tap_net, f"pc_data_{i}")
        pc_q.append(data)
        pc_out_pins.append(MacroPin(junction, Direction.SOUTH, tap_net))
    io_out_pins = MacroPin.from_bus(out_inst, "q", m)
    halted_y = max(ram_hi.y + 1, we_hi.y + 4)
    halted_ext = add_terminal_repeater(m, Vec3(panel_x, halted_y, rom_hi.z + 1), Direction.SOUTH, "ext_halted")

    clock_sinks = [MacroPin.from_port(ir_inst, "lock", m)]
    writeback_lock = MacroPin.from_port(wd_inst, "lock", m)
    phase_nets: list[MacroNet] = []
    if latched_wb is None:
        commit_z = z_s2 + 4
        for z in range(commit_z, commit_z + 4):
            m.set_block((panel_x, -1, z), Block.solid())
            m.set_block((panel_x, 0, z), Block.repeater(Direction.SOUTH, delay=4), net="commit_clk")
        clock_sinks.extend((writeback_lock, MacroPin(Vec3(panel_x, 0, commit_z), Direction.SOUTH, "commit_clk")))
        commit_out = MacroPin(Vec3(panel_x, 0, commit_z + 3), Direction.SOUTH, "commit_clk")
    else:
        instruction_ready = tap_instruction_lock(m, ir_inst)
        if instruction_ready is None:
            raise _LayoutRoutingError("The instruction latch does not expose its lock spine")
        phase_nets.append(MacroNet("writeback_lock", instruction_ready, [writeback_lock], allow_torch_vias=False))
        commit_out = MacroPin.from_port(wb_inst, "commit", m)

    pc_d = MacroPin.from_bus(pc_inst, "d", m)
    rom_addr = MacroPin.from_bus(rom_inst, "addr", m)
    rom_data = MacroPin.from_bus(rom_inst, "data", m)
    ir_d = MacroPin.from_bus(ir_inst, "d", m)
    ir_q = MacroPin.from_bus(ir_inst, "q", m)
    wd_d = MacroPin.from_bus(wd_inst, "d", m) if latched_wb is None else []
    wd_q = MacroPin.from_bus(wd_inst, "q", m) if latched_wb is None else []
    rf_r1 = MacroPin.from_bus(rf_inst, "raddr1", m)
    rf_r2 = MacroPin.from_bus(rf_inst, "raddr2", m)
    rf_wa = MacroPin.from_bus(rf_inst, "waddr", m)
    rf_wd = MacroPin.from_bus(return_inst, "data", m) if return_inst else MacroPin.from_bus(rf_inst, "wdata", m)
    if folded:
        rf_wa = extend_write_addresses(m, rf_wa)
    ram_addr = MacroPin.from_bus(ram_inst, "addr", m)
    ram_rd = MacroPin.from_bus(ram_inst, "rdata", m)
    pc1_a = MacroPin.from_bus(pc1_inst, "a", m)
    pc1_s = MacroPin.from_bus(pc1_inst, "sum", m)
    pcbr_a = MacroPin.from_bus(pcbr_inst, "a", m)
    pcbr_b = MacroPin.from_bus(pcbr_inst, "b", m)
    pcbr_s = MacroPin.from_bus(pcbr_inst, "sum", m)
    alub_b = MacroPin.from_bus(alub_inst, "b", m)
    alub_c = MacroPin.from_bus(alub_inst, "c", m)
    alub_sel = MacroPin.from_bus(alub_inst, "sel", m)
    npc_a = MacroPin.from_bus(npc_inst, "a", m)
    npc_b = MacroPin.from_bus(npc_inst, "b", m)
    npc_c = MacroPin.from_bus(npc_inst, "c", m)
    npc_d = MacroPin.from_bus(npc_inst, "d", m)
    npc_y = MacroPin.from_bus(npc_inst, "y", m)
    npc_sel = MacroPin.from_bus(npc_inst, "sel", m)
    wb_a = MacroPin.from_bus(wb_inst, "a", m)
    wb_b = MacroPin.from_bus(wb_inst, "b", m)
    wb_c = MacroPin.from_bus(wb_inst, "c", m)
    wb_d = MacroPin.from_bus(wb_inst, "d", m)
    wb_y = MacroPin.from_bus(wb_inst, "y", m)
    wb_sel = MacroPin.from_bus(wb_inst, "sel", m)
    link_inst = place_writeback_link(m, wb_y, rf_wd) if paired else None
    if paired and link_inst is None:
        raise _LayoutRoutingError("Writeback return pins do not match the paired tracks")
    operand_nets = build_operand_nets(m, rf_inst, alub_inst, alu_inst, ram_inst, out_inst, paired=paired_operands)
    alu_op_in = MacroPin.from_bus(alu_inst, "op", m)
    alu_res = MacroPin.from_bus(alu_inst, "result", m)
    ctrl_opc = MacroPin.from_bus(ctrl_inst, "addr", m)
    ctrl_d = MacroPin.from_bus(ctrl_inst, "data", m)
    ctrl_fn = MacroPin.from_bus(we_inst, "func", m)

    nets: list[MacroNet] = [
        MacroNet("clk", clk_ext, clock_sinks, allow_torch_vias=latched_wb is None),
        *phase_nets,
        MacroNet(
            "commit_clk",
            commit_out,
            [
                MacroPin.from_port(pc_inst, "clk", m),
                MacroPin.from_port(out_inst, "clk", m),
                MacroPin.from_port(return_inst or rf_inst, "clk", m),
                MacroPin.from_port(ram_inst, "clk", m),
            ],
            allow_torch_vias=latched_wb is None,
        ),
        MacroNet(
            "rst",
            rst_ext,
            [
                MacroPin.from_port(pc_inst, "rst", m),
                MacroPin.from_port(out_inst, "rst", m),
                MacroPin.from_port(we_inst, "rst", m),
            ],
        ),
    ]

    for i in range(8):
        sinks = [pc1_a[i], pcbr_b[i]]
        if i < rom_ab:
            sinks.append(rom_addr[i])
        nets.append(MacroNet(f"pc_{i}", pc_q[i], sinks))

    for i in range(16):
        nets.append(MacroNet(f"rom_{i}", rom_data[i], [ir_d[i]]))

    for i in range(16):
        sinks = []
        if i < 3:
            sinks.extend((ctrl_fn[i], alub_c[i], pcbr_a[i]))
        if 3 <= i <= 5:
            sinks.append(rf_r2[i - 3])
        if 6 <= i <= 8:
            sinks.append(rf_r1[i - 6])
        if 9 <= i <= 11:
            sinks.extend((rf_wa[i - 9], alub_c[i - 6], pcbr_a[i - 6]))
        if i == 11:
            sinks.extend((alub_c[6], alub_c[7], pcbr_a[6], pcbr_a[7]))
        if i < 6:
            sinks.append(alub_b[i])
        if i == 5:
            sinks.extend((alub_b[6], alub_b[7]))
        if i < 8:
            sinks.extend((wb_c[i], npc_c[i]))
        if 12 <= i <= 15:
            sinks.append(ctrl_opc[i - 12])
        nets.append(MacroNet(f"inst_{i}", ir_q[i], sinks))

    for i in range(8):
        nets.extend(operand_nets[i])
        res_sinks = [wb_a[i], npc_d[i]]
        if i < ram_ab:
            res_sinks.append(ram_addr[i])
        if i == 0:
            res_sinks.append(MacroPin.from_port(br_inst, "ar0", m))
        nets.append(MacroNet(f"alu_{i}", alu_res[i], res_sinks))
        if latched_wb is None:
            nets.append(MacroNet(f"ram_{i}", ram_rd[i], [wb_b[i]]))
        nets.append(MacroNet(f"pc1_{i}", pc1_s[i], [npc_a[i], wb_d[i]]))
        nets.append(MacroNet(f"pcbr_{i}", pcbr_s[i], [npc_b[i]]))
        nets.append(MacroNet(f"npc_{i}", npc_y[i], [pc_d[i]]))
        if latched_wb is None:
            nets.append(MacroNet(f"wb_{i}", wb_y[i], [wd_d[i]]))
            nets.append(MacroNet(f"rfwd_{i}", wd_q[i], [rf_wd[i]]))
        elif not paired:
            nets.append(MacroNet(f"wb_{i}", wb_y[i], [rf_wd[i]]))

    nets.extend(
        [
            MacroNet("c_raw_rf", ctrl_d[_B_RAW_RF], [MacroPin.from_port(we_inst, "raw_rf", m)]),
            MacroNet("c_raw_ram", ctrl_d[_B_RAW_RAM], [MacroPin.from_port(we_inst, "raw_ram", m)]),
            MacroNet("c_raw_out", ctrl_d[_B_RAW_OUT], [MacroPin.from_port(we_inst, "raw_out", m)]),
            MacroNet("c_is_alu", ctrl_d[_B_IS_ALU], [MacroPin.from_port(we_inst, "is_alu", m)]),
            MacroNet("c_op0f", ctrl_d[_B_OP0_FORCE], [MacroPin.from_port(we_inst, "op0f", m)]),
            MacroNet("c_op1f", ctrl_d[_B_OP1_FORCE], [MacroPin.from_port(we_inst, "op1f", m)]),
            MacroNet("c_beq", ctrl_d[_B_IS_BEQ], [MacroPin.from_port(br_inst, "beq", m)]),
            MacroNet("c_bne", ctrl_d[_B_IS_BNE], [MacroPin.from_port(br_inst, "bne", m)]),
            MacroNet("c_bltu", ctrl_d[_B_IS_BLT_U], [MacroPin.from_port(br_inst, "bltu", m)]),
            MacroNet("c_bge", ctrl_d[_B_IS_BGE], [MacroPin.from_port(br_inst, "bge", m)]),
            MacroNet("c_jalr", ctrl_d[_B_IS_JALR], [MacroPin.from_port(br_inst, "jalr", m)]),
            MacroNet("alu_zero", MacroPin.from_port(alu_inst, "zero", m), [MacroPin.from_port(br_inst, "az", m)]),
            MacroNet("rf_we", MacroPin.from_port(we_inst, "rf_we", m), [MacroPin.from_port(rf_inst, "we", m)]),
            MacroNet("ram_we", MacroPin.from_port(we_inst, "ram_we", m), [MacroPin.from_port(ram_inst, "we", m)]),
            MacroNet("out_we", MacroPin.from_port(we_inst, "out_we", m), [MacroPin.from_port(out_inst, "we", m)]),
            MacroNet("pc_we", ctrl_d[_B_PC_WE], [MacroPin.from_port(pc_inst, "we", m)]),
            MacroNet("halted", ctrl_d[_B_HALTED], [halted_ext]),
            MacroNet("alub_s0", ctrl_d[_B_ALUB_SEL0], [alub_sel[0]]),
            MacroNet("alub_s1", ctrl_d[_B_ALUB_SEL1], [alub_sel[1]]),
            MacroNet("wb_s0", ctrl_d[_B_WB_SEL0], [wb_sel[0]]),
            MacroNet("wb_s1", ctrl_d[_B_WB_SEL1], [wb_sel[1]]),
            MacroNet("npc_s0", MacroPin.from_port(br_inst, "npc0", m), [npc_sel[0]]),
            MacroNet("npc_s1", ctrl_d[_B_NPC_SEL1], [npc_sel[1]]),
            MacroNet("alu_op0", MacroPin.from_port(we_inst, "alu_op0", m), [alu_op_in[0]]),
            MacroNet("alu_op1", MacroPin.from_port(we_inst, "alu_op1", m), [alu_op_in[1]]),
            MacroNet("alu_op2", MacroPin.from_port(we_inst, "alu_op2", m), [alu_op_in[2]]),
            MacroNet("alu_op3", ctrl_d[_B_ALU_OP3], [alu_op_in[3]]),
        ]
    )
    if folded:
        nets = prewire_sign_extensions(m, nets, alub_b, alub_c, pcbr_a)
    if paired_results:
        nets = prewire_result_paths(m, nets, alu_inst, npc_inst, pc1_inst, pcbr_inst, br_inst)

    reserved = io_keepout(
        input_pins=[(pin.pos, pin.signal_dir) for pin in (clk_ext, rst_ext)],
        output_pins=[
            (pin.pos, pin.signal_dir)
            for pin in (*pc_out_pins, *io_out_pins, halted_ext)
        ],
    )
    if latched_wb is not None:
        m.to_world(validate=True, verify_crosstalk=True)

    if flow is not None:
        flow_cfg = flow
    elif latched_wb is not None:
        flow_cfg = compact_datapath_flow(return_style=return_style, has_read_face=has_read_face)
    else:
        flow_cfg = general_datapath_flow(
            spacious=is_spacious, standard_memory=eff_rom_words == ram_words == 16 and not ram_is_wide,
        )

    flow_res = run_macro_flow(m, nets, config=flow_cfg, keepout=reserved)
    if not flow_res.success:
        raise _LayoutRoutingError(f"build_cpu8 3D macro routing failed: {flow_res}")
    m = flow_res.module

    m.add_port("clk", clk_ext.pos, PortDirection.INPUT, signal_dir=clk_ext.signal_dir)
    m.add_port("rst", rst_ext.pos, PortDirection.INPUT, signal_dir=rst_ext.signal_dir)
    m.add_bus("pc", [p.pos for p in pc_out_pins], PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("io_out", [p.pos for p in io_out_pins], PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("halted", halted_ext.pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    if not flow_cfg.verify_crosstalk:
        m.to_world(validate=True, verify_crosstalk=True)

    info = Cpu8LayoutInfo(
        rom_words=eff_rom_words,
        ram_words=ram_words,
        rom_addr_bits=rom_ab,
        ram_addr_bits=ram_ab,
        pc_inst=pc_inst,
        rom_inst=rom_inst,
        ctrl_inst=ctrl_inst,
        rf_inst=rf_inst,
        alu_inst=alu_inst,
        ram_inst=ram_inst,
        out_inst=out_inst,
        instruction_inst=ir_inst,
        writeback_inst=wb_inst,
        writeback_return_inst=return_inst,
        writeback_link_inst=link_inst,
        increment_inst=pc1_inst,
    )
    return m, info


__all__ = ["build_cpu8"]
