"""RV32I memory, MMIO, alignment, control, writeback, and register-file hardware slots."""

from __future__ import annotations

from circuits.lib.legacy.memory import build_ram, build_register, build_register_file, build_rom
from circuits.rv32i.hw.context import Rv32iBuildCtx, _wire_register_ctrl
from circuits.rv32i.hw.control import build_rv32i_control
from circuits.rv32i.hw.mem_align import build_rv32i_load_align, build_rv32i_store_align
from rsceda.hdl.floorplan import (
    allow_pin,
    drop_and_turn_south_input,
    drop_side_input_along_x,
    drop_side_input_along_z,
    drop_south_input,
    place_in_slot,
    route_stacked_return,
)
from rsceda.sim.types import Block, Direction


def build_rv32i_mem_and_ctrl(
    ctx: Rv32iBuildCtx,
    *,
    ram_words: int,
    ram_ab: int,
    has_rodata: bool,
    padded_rodata: list[int],
    drom_ab: int,
) -> None:
    """Place and wire slots 1 through 8 of the RV32I processor."""
    m = ctx.m
    bp = ctx.bp
    cfg = ctx.cfg
    Z_MOD = ctx.z_mod
    y_bp = ctx.y_bp
    col_clr = ctx.col_clr
    ret_pitch = ctx.ret_pitch
    pair_bend = ctx.pair_bend
    sources = ctx.sources
    add_dest = ctx.add_dest
    reg32_unit = ctx.reg32_unit


    # 1. Halt Latch (1-bit) + MMIO Output Register (32-bit)
    halt_inst, halt_lo, halt_hi = place_in_slot(
        m,
        build_register(1, layout=cfg),
        slot_x=ctx.cursor_x + (col_clr + 4),
        target_min_z=Z_MOD,
        rot_cw=1,
        name="halt_ff",
    )
    hd0 = halt_inst.bus_positions("d")[0]
    m.set_block((hd0.x, 0, hd0.z - 1), Block.solid(), allow_shared_solid=True)
    m.set_block((hd0.x, 1, hd0.z - 1), Block.repeater(Direction.SOUTH, delay=1), net="halt_const1")
    m.set_block((hd0.x, 1, hd0.z - 2), Block.redstone_block(), net="halt_const1")
    allow_pin(m, "halt_const1", hd0)
    _wire_register_ctrl(m, bp, halt_inst, we_net="halt_set", add_dest=add_dest)

    halt_q = halt_inst.bus_positions("q")[0]
    halt_ret = route_stacked_return(
        m,
        pins=[(halt_q, "halted", "")],
        z_turn_base=halt_hi.z + 6,
        x_ret_start=halt_hi.x + 4,
        bp=bp,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
    )
    ctx.register_sources(halt_ret, side="south")
    ctx.cursor_x = halt_hi.x + 4 + ret_pitch + 8

    out_inst, out_lo, out_hi = place_in_slot(
        m,
        reg32_unit,
        slot_x=ctx.cursor_x + (col_clr + 4),
        target_min_z=Z_MOD,
        rot_cw=1,
        name="out_reg",
    )
    for b, p in enumerate(out_inst.bus_positions("d")):
        xd = bp.reserve_x(p.x)
        add_dest(f"rd2_{b}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_rd2_{b}", target_net="", y_bp=y_bp)
    _wire_register_ctrl(m, bp, out_inst, we_net="io_we", add_dest=add_dest)
    ctx.cursor_x = out_hi.x + 8

    # 2. StoreAlign (rot_cw=1: rs2 -> bank0..3 write data for SB/SH/SW)
    sa_inst, sa_lo, sa_hi = place_in_slot(
        m, build_rv32i_store_align(), slot_x=ctx.cursor_x + col_clr, target_min_z=Z_MOD, rot_cw=1, name="store_align"
    )
    for b, p in enumerate(sa_inst.bus_positions("rs2")):
        xd = bp.reserve_x(p.x)
        add_dest(f"rd2_{b}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_rd2_{b}", target_net="", y_bp=y_bp)
    for b, p in enumerate(sa_inst.bus_positions("funct3_lo")):
        xd = bp.reserve_x(sa_hi.x + col_clr + col_clr * b)
        add_dest(f"inst_{12 + b}", xd)
        drop_side_input_along_z(
            m, x_dst=xd, target=p, sdir=Direction.WEST, net=f"bp_inst_{12 + b}", target_net="", y_bp=y_bp
        )
    sa_out_pins = []
    for bank_idx in range(4):
        for b, p in enumerate(sa_inst.bus_positions(f"bank{bank_idx}")):
            sa_out_pins.append((p, f"sa_b{bank_idx}_{b}", ""))
    sa_x_ret = sa_hi.x + col_clr + 2 * col_clr + 2
    sa_ret = route_stacked_return(
        m,
        pins=sa_out_pins,
        z_turn_base=sa_hi.z + 6,
        x_ret_start=sa_x_ret,
        bp=bp,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
    )
    ctx.register_sources(sa_ret, side="south")
    ctx.cursor_x = sa_x_ret + 32 * ret_pitch + 6

    # 3. Byte-Addressable Data RAM (4 x RAM(ram_words, 8))
    ram8_unit = build_ram(ram_words, 8, layout=cfg)
    ram_west_margin = ram_ab * col_clr + 6
    ram_early = 2 * ram_ab + 4
    ram_out_prefix = "ram_raw" if has_rodata else "mem_raw"

    for bank_idx in range(4):
        r_inst, r_lo, r_hi = place_in_slot(
            m,
            ram8_unit,
            slot_x=ctx.cursor_x + ram_west_margin,
            target_min_z=Z_MOD + 8,
            name=f"ram_b{bank_idx}",
        )
        for b, p in enumerate(r_inst.bus_positions("waddr")):
            xd = bp.reserve_x(p.x)
            add_dest(f"alu_{b + 2}", xd)
            drop_south_input(
                m, x_dst=xd, target=p, net=f"bp_alu_{b + 2}", target_net="", early_z_offset=ram_early, y_bp=y_bp
            )
        for b, p in enumerate(r_inst.bus_positions("raddr")):
            xd = bp.reserve_x(r_lo.x - col_clr * (ram_ab - b))
            add_dest(f"alu_{b + 2}", xd)
            drop_and_turn_south_input(
                m, x_dst=xd, target=p, net=f"bp_alu_{b + 2}", target_net="", z_turn=p.z - 2 - 2 * b, y_bp=y_bp
            )
        for b, p in enumerate(r_inst.bus_positions("wdata")):
            xd = bp.reserve_x(p.x)
            add_dest(f"sa_b{bank_idx}_{b}", xd)
            drop_south_input(m, x_dst=xd, target=p, net=f"bp_sa_b{bank_idx}_{b}", target_net="", y_bp=y_bp)

        r_clk_p = r_inst.port_pos("clk")
        r_we_p = r_inst.port_pos("we")
        xd_r_we = bp.reserve_x(r_clk_p.x - 2 * col_clr)
        xd_r_clk = bp.reserve_x(r_clk_p.x - col_clr)
        add_dest(f"bank_we_{bank_idx}", xd_r_we)
        add_dest("clk", xd_r_clk)
        drop_side_input_along_z(
            m, x_dst=xd_r_clk, target=r_clk_p, sdir=Direction.EAST, net="bp_clk", target_net="", y_bp=y_bp
        )
        drop_side_input_along_z(
            m,
            x_dst=xd_r_we,
            target=r_we_p,
            sdir=Direction.EAST,
            net=f"bp_bank_we_{bank_idx}",
            target_net="",
            y_bp=y_bp,
        )

        r_ret = route_stacked_return(
            m,
            pins=[
                (p, f"{ram_out_prefix}_{bank_idx * 8 + b}", "")
                for b, p in enumerate(r_inst.bus_positions("rdata"))
            ],
            z_turn_base=r_hi.z + 6,
            x_ret_start=r_hi.x + 4,
            bp=bp,
            pitch=ret_pitch,
            num_decks=ctx.return_decks,
        )
        ctx.register_sources(r_ret, side="south")
        ctx.cursor_x = r_hi.x + 4 + 8 * ret_pitch + 6

    # 4. Optional .rodata DROM + RAM/DROM Mux
    if has_rodata:
        drom_unit = build_rom(padded_rodata, width=32, col_pitch=3)
        drom_inst, drom_lo, drom_hi = place_in_slot(
            m, drom_unit, slot_x=ctx.cursor_x + col_clr, target_min_z=Z_MOD, name="drom"
        )
        for b, p in enumerate(drom_inst.bus_positions("addr")):
            xd = bp.reserve_x(p.x)
            add_dest(f"alu_{b + 2}", xd)
            drop_south_input(m, x_dst=xd, target=p, net=f"bp_alu_{b + 2}", target_net="", y_bp=y_bp)
        drom_ret = route_stacked_return(
            m,
            pins=[(p, f"drom_{b}", "") for b, p in enumerate(drom_inst.bus_positions("data"))],
            z_turn_base=drom_hi.z + 6,
            x_ret_start=drom_hi.x + 4,
            bp=bp,
            pitch=ret_pitch,
            num_decks=ctx.return_decks,
        )
        ctx.register_sources(drom_ret, side="south")
        ctx.cursor_x = drom_hi.x + 4 + 32 * ret_pitch + 6

        if not ctx.dual_sided:
            ctx.place_mux2_32(
                "mem_src_mux",
                a_nets=[f"ram_raw_{b}" for b in range(32)],
                b_nets=[f"drom_{b}" for b in range(32)],
                sel_net="rodata_sel",
                out_prefix="mem_raw",
            )

    # 5. LoadAlign (rot_cw=1: mem_raw -> LB/LBU/LH/LHU/LW aligned load_data)
    la_inst, la_lo, la_hi = place_in_slot(
        m, build_rv32i_load_align(), slot_x=ctx.cursor_x + col_clr, target_min_z=Z_MOD, rot_cw=1, name="load_align"
    )
    for b, p in enumerate(la_inst.bus_positions("raw")):
        xd = bp.reserve_x(p.x)
        add_dest(f"mem_raw_{b}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_mem_raw_{b}", target_net="", y_bp=y_bp)
    la_ctrl_nets = ["alu_0", "alu_1", "inst_12", "inst_13", "inst_14"]
    for b, p in enumerate(la_inst.bus_positions("ctrl")):
        xd = bp.reserve_x(la_hi.x + col_clr + col_clr * b)
        add_dest(la_ctrl_nets[b], xd)
        drop_side_input_along_z(
            m, x_dst=xd, target=p, sdir=Direction.WEST, net=f"bp_{la_ctrl_nets[b]}", target_net="", y_bp=y_bp
        )
    la_x_ret = la_hi.x + col_clr + 5 * col_clr + 2
    la_ret = route_stacked_return(
        m,
        pins=[(p, f"load_{b}", "") for b, p in enumerate(la_inst.bus_positions("data"))],
        z_turn_base=la_hi.z + 6,
        x_ret_start=la_x_ret,
        bp=bp,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
    )
    ctx.register_sources(la_ret, side="south")
    ctx.cursor_x = la_x_ret + 32 * ret_pitch + 6

    # 6. RV32I PLA Control Unit
    ctrl_west_margin = 5 * col_clr + 12
    ctrl_inst, ctrl_lo, ctrl_hi = place_in_slot(
        m, build_rv32i_control(), slot_x=ctx.cursor_x + ctrl_west_margin, target_min_z=Z_MOD, name="ctrl"
    )
    for b, p in enumerate(ctrl_inst.bus_positions("opcode5")):
        xd = bp.reserve_x(p.x)
        add_dest(f"inst_{2 + b}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_inst_{2 + b}", target_net="", y_bp=y_bp)
    for b, p in enumerate(ctrl_inst.bus_positions("funct3")):
        xd = bp.reserve_x(p.x)
        add_dest(f"inst_{12 + b}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_inst_{12 + b}", target_net="", y_bp=y_bp)
    addr_hi_nets = ["alu_31", "alu_28", "alu_20", "alu_16", "alu_15"]
    for b, p in enumerate(ctrl_inst.bus_positions("addr_hi")):
        xd = bp.reserve_x(p.x)
        add_dest(addr_hi_nets[b], xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_{addr_hi_nets[b]}", target_net="", y_bp=y_bp)
    bmk_nets = ["alu_0", "alu_1", "inst_12", "inst_13"]
    for b, p in enumerate(ctrl_inst.bus_positions("bmask_key")):
        xd = bp.reserve_x(p.x)
        add_dest(bmk_nets[b], xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_{bmk_nets[b]}", target_net="", y_bp=y_bp)

    ctrl_side_specs = [
        ("halted", ctrl_inst.port_pos("halted_in")),
        ("inst_30", ctrl_inst.port_pos("inst30")),
        ("alu_zero", ctrl_inst.port_pos("alu_zero")),
        ("alu_0", ctrl_inst.port_pos("alu_res0")),
        ("rst", ctrl_inst.port_pos("rst")),
    ]
    for idx, (bp_name, pos) in enumerate(ctrl_side_specs):
        xd = bp.reserve_x(ctrl_lo.x - 8 - col_clr * idx)
        add_dest(bp_name, xd)
        drop_side_input_along_x(
            m, x_dst=xd, target=pos, sdir=Direction.EAST, net=f"bp_{bp_name}", target_net="", y_bp=y_bp
        )

    ctrl_out_pins = [
        (ctrl_inst.port_pos("pc_we"), "pc_we", ""),
        (ctrl_inst.port_pos("rf_we"), "rf_we", ""),
        (ctrl_inst.port_pos("halt_set"), "halt_set", ""),
        (ctrl_inst.port_pos("io_we"), "io_we", ""),
        (ctrl_inst.port_pos("alu_b_sel"), "alu_b_sel", ""),
        (ctrl_inst.bus_positions("alu_a_sel")[0], "alu_a_sel_0", ""),
        (ctrl_inst.bus_positions("alu_a_sel")[1], "alu_a_sel_1", ""),
        (ctrl_inst.bus_positions("wb_sel")[0], "wb_sel_0", ""),
        (ctrl_inst.bus_positions("wb_sel")[1], "wb_sel_1", ""),
        (ctrl_inst.bus_positions("imm_fmt")[0], "imm_fmt_0", ""),
        (ctrl_inst.bus_positions("imm_fmt")[1], "imm_fmt_1", ""),
        (ctrl_inst.bus_positions("imm_fmt")[2], "imm_fmt_2", ""),
        (ctrl_inst.bus_positions("alu_op")[0], "alu_op_0", ""),
        (ctrl_inst.bus_positions("alu_op")[1], "alu_op_1", ""),
        (ctrl_inst.bus_positions("alu_op")[2], "alu_op_2", ""),
        (ctrl_inst.bus_positions("alu_op")[3], "alu_op_3", ""),
        (ctrl_inst.bus_positions("next_pc_sel")[0], "npc_sel_0", ""),
        (ctrl_inst.bus_positions("next_pc_sel")[1], "npc_sel_1", ""),
        (ctrl_inst.bus_positions("bank_we")[0], "bank_we_0", ""),
        (ctrl_inst.bus_positions("bank_we")[1], "bank_we_1", ""),
        (ctrl_inst.bus_positions("bank_we")[2], "bank_we_2", ""),
        (ctrl_inst.bus_positions("bank_we")[3], "bank_we_3", ""),
    ]
    if has_rodata:
        ctrl_out_pins.append((ctrl_inst.port_pos("rodata_sel"), "rodata_sel", ""))

    ctrl_ret = route_stacked_return(
        m,
        pins=ctrl_out_pins,
        z_turn_base=ctrl_hi.z + 6,
        x_ret_start=ctrl_hi.x + 4,
        bp=bp,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
    )
    ctx.register_sources(ctrl_ret, side="south")
    io_we_ext_pos = ctrl_inst.port_pos("io_we")
    ctx.cursor_x = ctrl_hi.x + 4 + len(ctrl_out_pins) * ret_pitch + 6

    # 7. WB 3:1 Mux (single bus_mux3(32), placed on North side in dual-sided mode)
    if not ctx.dual_sided:
        ctx.place_mux3_32(
            "wb_mux3",
            a_nets=[f"alu_{b}" for b in range(32)],
            b_nets=[f"load_{b}" for b in range(32)],
            c_nets=[f"pc4_{b}" for b in range(32)],
            sel0_net="wb_sel_0",
            sel1_net="wb_sel_1",
            out_prefix="wb",
        )

    # 8. Register File (32 x 32-bit, hardwired x0 = 0)
    rf_west_margin = 10 * col_clr + 6
    rf_inst, rf_lo, rf_hi = place_in_slot(
        m,
        build_register_file(32, 32, zero_reg=True, layout=cfg),
        slot_x=ctx.cursor_x + rf_west_margin,
        target_min_z=Z_MOD + 8,
        name="rf",
    )
    for b, p in enumerate(rf_inst.bus_positions("waddr")):
        xd = bp.reserve_x(p.x)
        add_dest(f"inst_{7 + b}", xd)
        drop_south_input(
            m, x_dst=xd, target=p, net=f"bp_inst_{7 + b}", target_net="", early_z_offset=14, y_bp=y_bp
        )
    if y_bp > 14:
        r2_inner_off, r1_inner_off = 0, 5 * col_clr
    else:
        r1_inner_off, r2_inner_off = 0, 5 * col_clr
    for b, p in enumerate(rf_inst.bus_positions("raddr2")):
        xd = bp.reserve_x(rf_lo.x - r2_inner_off - col_clr * (5 - b))
        add_dest(f"inst_{20 + b}", xd)
        drop_and_turn_south_input(
            m, x_dst=xd, target=p, net=f"bp_inst_{20 + b}", target_net="", z_turn=p.z - 2 - 2 * b, y_bp=y_bp
        )
    for b, p in enumerate(rf_inst.bus_positions("raddr1")):
        xd = bp.reserve_x(rf_lo.x - r1_inner_off - col_clr * (5 - b))
        add_dest(f"inst_{15 + b}", xd)
        drop_and_turn_south_input(
            m, x_dst=xd, target=p, net=f"bp_inst_{15 + b}", target_net="", z_turn=p.z - 2 - 2 * b, y_bp=y_bp
        )
    for b, p in enumerate(rf_inst.bus_positions("wdata")):
        xd = bp.reserve_x(p.x)
        add_dest(f"wb_{b}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_wb_{b}", target_net="", y_bp=y_bp)

    rf_clk_p = rf_inst.port_pos("clk")
    rf_we_p = rf_inst.port_pos("we")
    xd_rf_we = bp.reserve_x(rf_clk_p.x - 2 * col_clr)
    xd_rf_clk = bp.reserve_x(rf_clk_p.x - col_clr)
    add_dest("rf_we", xd_rf_we)
    add_dest("clk", xd_rf_clk)
    drop_side_input_along_z(
        m, x_dst=xd_rf_clk, target=rf_clk_p, sdir=Direction.EAST, net="bp_clk", target_net="", y_bp=y_bp
    )
    drop_side_input_along_z(
        m, x_dst=xd_rf_we, target=rf_we_p, sdir=Direction.EAST, net="bp_rf_we", target_net="", y_bp=y_bp
    )

    rd1_decks = min(2, ctx.return_decks)
    rf_rd1_ret = route_stacked_return(
        m,
        pins=[(p, f"rd1_{b}", "") for b, p in enumerate(rf_inst.bus_positions("rdata1"))],
        z_turn_base=rf_hi.z + 6,
        x_ret_start=rf_hi.x + 4,
        bp=bp,
        pitch=ret_pitch,
        num_decks=rd1_decks,
    )
    ctx.register_sources(rf_rd1_ret, side="south")
    z_after_rd1 = rf_hi.z + 6 + ((32 + rd1_decks - 1) // rd1_decks) * ret_pitch + 4
    rf_rd2_ret = route_stacked_return(
        m,
        pins=[(p, f"rd2_{b}", "") for b, p in enumerate(rf_inst.bus_positions("rdata2"))],
        z_turn_base=z_after_rd1 + 10,
        x_ret_start=rf_hi.x + 4 + 32 * ret_pitch,
        bp=bp,
        y_drop_start_z=z_after_rd1,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
    )
    ctx.register_sources(rf_rd2_ret, side="south")
    ctx.cursor_x = rf_hi.x + 4 + 64 * ret_pitch + 6

    ctx.halt_inst = halt_inst
    ctx.halt_q = halt_q
    ctx.out_inst = out_inst
    ctx.ctrl_inst = ctrl_inst
    ctx.rf_inst = rf_inst
    ctx.io_we_ext_pos = io_we_ext_pos
    ctx.la_lo_x = la_lo.x
    ctx.rf_lo_x = rf_lo.x
