"""RedCore-8 front-end hardware slots: ROM/IR_latch, Control, PC, NextPC, and RegisterFile."""

from __future__ import annotations

from circuits.cpu8.hw.context import Cpu8BuildCtx
from circuits.cpu8.hw.control import build_cpu8_control
from circuits.lib.arithmetic import build_ripple_carry_adder
from circuits.lib.memory import build_register_file, build_rom
from circuits.lib.mux_tree import build_bus_mux4
from rsceda.hdl.floorplan import (
    allow_pin,
    drop_and_turn_south_input,
    drop_side_input_along_x,
    drop_side_input_along_z,
    drop_south_input,
    place_in_slot,
    route_stacked_return,
)
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def build_cpu8_frontend(
    ctx: Cpu8BuildCtx,
    *,
    padded_prog: list[int],
    rom_ab: int,
) -> None:
    """Place and wire slots 1 through 7 of the RedCore-8 CPU."""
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
    reg8_unit = ctx.reg8_unit

    # =========================================================================
    # 1. ROM (eff_rom_words x 16, col_pitch=6) + active-high-lock 16-bit IR_latch
    # =========================================================================
    rom_unit = build_rom(padded_prog, width=16, col_pitch=4 if cfg.alu_unified_core else 6)
    rom_inst, rom_lo, rom_hi = place_in_slot(
        m, rom_unit, slot_x=ctx.cursor_x + col_clr + 4, target_min_z=Z_MOD, name="rom"
    )
    rom_outs = rom_inst.bus_positions("data")
    z_rom_out = rom_outs[0].z

    # Attach 16-bit active-high-lock IR_latch directly South of ROM.data:
    #   z_rom_out + 1: REPEATER(SOUTH, 1) (boosts ROM bit to 15)
    #   z_rom_out + 2: REPEATER(SOUTH, 1) (LOCKED whenever clk == 1 via East side repeater!)
    #   z_rom_out + 3: DUST -> inst[b]
    ir_q_pins: list[tuple[Vec3, str, str]] = []
    ir_drop_xs = {p.x - 3 for p in rom_outs}
    z_ir_clk_sp = z_rom_out + 1
    z_ir_lock = z_rom_out + 2

    # IR_latch clk spine enters from West side of ROM via Z-descending column
    x_ir_clk_dst = bp.reserve_x(rom_lo.x - col_clr)
    add_dest("clk", x_ir_clk_dst)
    x_ir_spine_start = rom_outs[0].x - 5
    drop_side_input_along_z(
        m,
        x_dst=x_ir_clk_dst,
        target=Vec3(x_ir_spine_start, 3, z_ir_clk_sp),
        sdir=Direction.EAST,
        net="bp_clk",
        target_net="ir_clk",
        y_bp=y_bp,
    )
    m.set_block((x_ir_spine_start, 2, z_ir_clk_sp), Block.glass())
    m.set_block((x_ir_spine_start, 3, z_ir_clk_sp), Block.repeater(Direction.EAST, delay=1), net="ir_clk")
    max_ir_drop_x = max(ir_drop_xs)
    dist_ic = 0
    for x in range(x_ir_spine_start + 1, max_ir_drop_x + 1):
        if x in ir_drop_xs:
            m.set_block((x, 2, z_ir_clk_sp), Block.solid(), net="ir_clk")
            m.set_block((x, 3, z_ir_clk_sp), Block.dust(), net="ir_clk")
            dist_ic += 1
        elif dist_ic >= 8 and x < max_ir_drop_x:
            m.set_block((x, 2, z_ir_clk_sp), Block.glass())
            m.set_block((x, 3, z_ir_clk_sp), Block.repeater(Direction.EAST, delay=1), net="ir_clk")
            dist_ic = 0
        else:
            m.set_block((x, 2, z_ir_clk_sp), Block.glass())
            m.set_block((x, 3, z_ir_clk_sp), Block.dust(), net="ir_clk")
            dist_ic += 1

    for b, rp in enumerate(rom_outs):
        xb = rp.x
        pre_net = f"ir_pre_{b}"
        q_net = f"ir_q_{b}"
        m.set_block((xb, -1, z_rom_out + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xb, 0, z_rom_out + 1), Block.repeater(Direction.SOUTH, delay=1), net=pre_net)
        m.allow_net_coupling(f"rom.bit_{b}", pre_net)

        m.set_block((xb, -1, z_ir_lock), Block.solid(), allow_shared_solid=True)
        m.set_block((xb, 0, z_ir_lock), Block.repeater(Direction.SOUTH, delay=1), net=q_net)
        m.allow_net_coupling(pre_net, q_net)
        m.allow_net_coupling("ir_clk", q_net)

        m.set_block((xb, -1, z_rom_out + 3), Block.solid(), allow_shared_solid=True)
        m.set_block((xb, 0, z_rom_out + 3), Block.dust(), net=q_net)

        # Drop ir_clk into side of lock repeater at (xb - 1, 0, z_ir_lock)
        m.set_block((xb - 3, 1, z_ir_lock), Block.solid(), net="ir_clk")
        m.set_block((xb - 3, 2, z_ir_lock), Block.dust(), net="ir_clk")
        m.set_block((xb - 2, -1, z_ir_lock), Block.solid(), allow_shared_solid=True)
        m.set_block((xb - 2, 0, z_ir_lock), Block.solid(), net="ir_clk")
        m.set_block((xb - 2, 1, z_ir_lock), Block.dust(), net="ir_clk")
        m.set_block((xb - 1, -1, z_ir_lock), Block.solid(), allow_shared_solid=True)
        m.set_block((xb - 1, 0, z_ir_lock), Block.repeater(Direction.EAST, delay=1), net="ir_clk")

        ir_q_pins.append((Vec3(xb, 0, z_rom_out + 3), f"inst_{b}", q_net))

    # Return inst[0..15] up ROM's East corridor
    rom_ret = route_stacked_return(
        m,
        pins=ir_q_pins,
        z_turn_base=z_rom_out + 6,
        x_ret_start=rom_hi.x + 4,
        bp=bp,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
    )
    ctx.register_sources(rom_ret, side="south")
    # ROM addr inputs (pc[0..rom_ab-1])
    for b, p in enumerate(rom_inst.bus_positions("addr")):
        xd = bp.reserve_x(p.x)
        add_dest(f"pc_{b}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_pc_{b}", target_net=f"rom.dec.a{b}", y_bp=y_bp)

    ctx.cursor_x = rom_hi.x + 4 + 16 * ret_pitch + 6

    # =========================================================================
    # 2. ControlUnit (6 West side inputs + 4 North opcode inputs + 15 South outputs)
    # =========================================================================
    ctrl_west_margin = 6 * col_clr + 6
    ctrl_inst, ctrl_lo, ctrl_hi = place_in_slot(
        m, build_cpu8_control(), slot_x=ctx.cursor_x + ctrl_west_margin, target_min_z=Z_MOD, name="ctrl"
    )
    for b, p in enumerate(ctrl_inst.bus_positions("opcode")):
        xd = bp.reserve_x(p.x)
        add_dest(f"inst_{12 + b}", xd)
        drop_south_input(
            m, x_dst=xd, target=p, net=f"bp_inst_{12 + b}", target_net=f"ctrl.ctrl_rom.dec.a{b}", y_bp=y_bp
        )

    # Side inputs on West face (innermost column goes to Northmost pin rst so zero crossings!)
    ctrl_side_specs = [
        ("rst", ctrl_inst.port_pos("rst"), "ctrl.rst_sp"),
        ("inst_0", ctrl_inst.bus_positions("func")[0], "ctrl.nfunc_0_raw"),
        ("inst_1", ctrl_inst.bus_positions("func")[1], "ctrl.nfunc_1_raw"),
        ("inst_2", ctrl_inst.bus_positions("func")[2], "ctrl.nfunc_2_raw"),
        ("alu_zero", ctrl_inst.port_pos("alu_zero"), "ctrl.alu_zero_in"),
        ("alu_0", ctrl_inst.port_pos("alu_res0"), "ctrl.alu_res0_in"),
    ]
    for idx, (bp_name, pos, tnet) in enumerate(ctrl_side_specs):
        xd = bp.reserve_x(ctrl_lo.x - col_clr - col_clr * idx)
        add_dest(bp_name, xd)
        drop_side_input_along_z(
            m, x_dst=xd, target=pos, sdir=Direction.EAST, net=f"bp_{bp_name}", target_net=tnet, y_bp=y_bp
        )

    # Control outputs (14 routed to backplane + halted exposed externally AND routed if needed)
    ctrl_out_pins = [
        (ctrl_inst.port_pos("rf_we"), "rf_we", "ctrl.c0_post"),
        (ctrl_inst.port_pos("ram_we"), "ram_we", "ctrl.c1_post"),
        (ctrl_inst.port_pos("out_we"), "out_we", "ctrl.c2_post"),
        (ctrl_inst.port_pos("pc_we"), "pc_we", "ctrl.c3_pre"),
        (ctrl_inst.bus_positions("alu_b_sel")[0], "alu_b_sel_0", "ctrl.c5_pre"),
        (ctrl_inst.bus_positions("alu_b_sel")[1], "alu_b_sel_1", "ctrl.c6_pre"),
        (ctrl_inst.bus_positions("wb_sel")[0], "wb_sel_0", "ctrl.c7_pre"),
        (ctrl_inst.bus_positions("wb_sel")[1], "wb_sel_1", "ctrl.c8_pre"),
        (ctrl_inst.bus_positions("alu_op")[0], "alu_op_0", "ctrl.c11_post"),
        (ctrl_inst.bus_positions("alu_op")[1], "alu_op_1", "ctrl.c13_post"),
        (ctrl_inst.bus_positions("alu_op")[2], "alu_op_2", "ctrl.c15_post"),
        (ctrl_inst.bus_positions("alu_op")[3], "alu_op_3", "ctrl.c9_pre"),
        (ctrl_inst.bus_positions("next_pc_sel")[0], "npc_sel_0", "ctrl.c20_pre"),
        (ctrl_inst.bus_positions("next_pc_sel")[1], "npc_sel_1", "ctrl.c10_pre"),
    ]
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
    halted_out_pos = ctrl_inst.port_pos("halted")
    ctx.cursor_x = ctrl_hi.x + 4 + len(ctrl_out_pins) * ret_pitch + 6

    # =========================================================================
    # 3. PC Register (8-bit, rot_cw=1)
    # =========================================================================
    pc_inst, pc_lo, pc_hi = place_in_slot(
        m, reg8_unit, slot_x=ctx.cursor_x + (col_clr + 4), target_min_z=Z_MOD, rot_cw=1, name="pc"
    )
    for b, p in enumerate(pc_inst.bus_positions("d")):
        xd = bp.reserve_x(p.x)
        add_dest(f"next_pc_{b}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_next_pc_{b}", target_net=f"pc.d_{b}", y_bp=y_bp)
    # PC control pins: rst and we straight down (or we bent -1 West when col_clr > 2), clk descends West then jogs East!
    pc_rst_p = pc_inst.port_pos("rst")
    pc_we_p = pc_inst.port_pos("we")
    pc_clk_p = pc_inst.port_pos("clk")
    xd_pc_clk = bp.reserve_x(pc_clk_p.x - 4)
    xd_pc_rst = bp.reserve_x(pc_rst_p.x)
    xd_pc_we = bp.reserve_x(pc_we_p.x + pair_bend)
    add_dest("clk", xd_pc_clk)
    add_dest("rst", xd_pc_rst)
    add_dest("pc_we", xd_pc_we)
    drop_south_input(m, x_dst=xd_pc_rst, target=pc_rst_p, net="bp_rst", target_net="pc.rst_in", y_bp=y_bp)
    drop_south_input(
        m, x_dst=xd_pc_we, target=pc_we_p, net="bp_pc_we", target_net="pc.ctrl_or.in_a", y_bp=y_bp
    )
    drop_south_input(
        m,
        x_dst=xd_pc_clk,
        target=Vec3(xd_pc_clk, 1, pc_clk_p.z - 1),
        net="bp_clk",
        target_net="bp_clk",
        y_bp=y_bp,
    )
    m.set_block((xd_pc_clk, 0, pc_clk_p.z - 1), Block.solid(), allow_shared_solid=True)
    m.set_block((xd_pc_clk, 1, pc_clk_p.z - 1), Block.dust(), net="bp_clk")
    m.set_block((xd_pc_clk + 1, 0, pc_clk_p.z - 1), Block.solid(), allow_shared_solid=True)
    m.set_block((xd_pc_clk + 1, 1, pc_clk_p.z - 1), Block.repeater(Direction.EAST, delay=1), net="bp_clk")
    for xj in range(xd_pc_clk + 2, pc_clk_p.x + 1):
        m.set_block((xj, 0, pc_clk_p.z - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xj, 1, pc_clk_p.z - 1), Block.dust(), net="bp_clk")
    allow_pin(m, "bp_clk", pc_clk_p)

    pc_out_pins = [
        (p, f"pc_{b}", f"pc.dff{b}.q") for b, p in enumerate(pc_inst.bus_positions("q"))
    ]
    pc_ret = route_stacked_return(
        m,
        pins=pc_out_pins,
        z_turn_base=pc_hi.z + 6,
        x_ret_start=pc_hi.x + 4,
        bp=bp,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
    )
    ctx.register_sources(pc_ret, side="south")
    pc_ext_positions = pc_inst.bus_positions("q")
    ctx.cursor_x = pc_hi.x + 4 + 8 * ret_pitch + 6

    imm_s_nets = ["inst_0", "inst_1", "inst_2", "inst_9", "inst_10", "inst_11", "inst_11", "inst_11"]
    imm_i_nets = ["inst_0", "inst_1", "inst_2", "inst_3", "inst_4", "inst_5", "inst_5", "inst_5"]
    imm8_nets = [f"inst_{b}" for b in range(8)]

    if not ctx.dual_sided:
        # =========================================================================
        # 4. PC+1 Adder (8-bit, rot_cw=1, b=0, cin=REDSTONE_BLOCK)
        # =========================================================================
        adder8_unit = build_ripple_carry_adder(8, layout=cfg)
        pc1_inst, pc1_lo, pc1_hi = place_in_slot(
            m, adder8_unit, slot_x=ctx.cursor_x + col_clr, target_min_z=Z_MOD, rot_cw=1, name="pc1_add"
        )
        for b, p in enumerate(pc1_inst.bus_positions("a")):
            xd = bp.reserve_x(p.x)
            add_dest(f"pc_{b}", xd)
            drop_south_input(
                m,
                x_dst=xd,
                target=p,
                net=f"bp_pc_{b}",
                target_net=f"pc1_add.fa{b}.a_in",
                early_z_offset=max(6, p.z - pc1_lo.z + 2),
                y_bp=y_bp,
            )
        pc1_cin = pc1_inst.port_pos("cin")
        m.set_block((pc1_cin.x, pc1_cin.y, pc1_cin.z - 1), Block.redstone_block(), net="pc1_const_one")
        allow_pin(m, "pc1_const_one", pc1_cin)

        pc1_ret = route_stacked_return(
            m,
            pins=[(p, f"pc1_{b}", f"pc1_add.fa{b}.sum_out") for b, p in enumerate(pc1_inst.bus_positions("sum"))],
            z_turn_base=pc1_hi.z + 6,
            x_ret_start=pc1_hi.x + 4,
            bp=bp,
            pitch=ret_pitch,
            num_decks=ctx.return_decks,
        )
        ctx.register_sources(pc1_ret, side="south")
        ctx.cursor_x = pc1_hi.x + 4 + 8 * ret_pitch + 6

        # =========================================================================
        # 5. PC+imm_s Branch Adder (8-bit, rot_cw=1)
        # =========================================================================
        pcbr_inst, pcbr_lo, pcbr_hi = place_in_slot(
            m, adder8_unit, slot_x=ctx.cursor_x + col_clr, target_min_z=Z_MOD, rot_cw=1, name="pcbr_add"
        )
        for b, (pa, pb) in enumerate(zip(pcbr_inst.bus_positions("a"), pcbr_inst.bus_positions("b"))):
            xda = bp.reserve_x(pa.x + pair_bend)
            xdb = bp.reserve_x(pb.x - pair_bend)
            add_dest(f"pc_{b}", xda)
            add_dest(imm_s_nets[b], xdb)
            drop_south_input(
                m,
                x_dst=xda,
                target=pa,
                net=f"bp_pc_{b}",
                target_net=f"pcbr_add.fa{b}.a_in",
                early_z_offset=max(6, pa.z - pcbr_lo.z + 2),
                y_bp=y_bp,
            )
            drop_south_input(
                m,
                x_dst=xdb,
                target=pb,
                net=f"bp_{imm_s_nets[b]}",
                target_net=f"pcbr_add.fa{b}.b_in",
                early_z_offset=max(6, pb.z - pcbr_lo.z + 2),
                y_bp=y_bp,
            )
        pcbr_x_ret = pcbr_hi.x + (col_clr + 2 if pair_bend else 4)
        pcbr_ret = route_stacked_return(
            m,
            pins=[(p, f"pcbr_{b}", f"pcbr_add.fa{b}.sum_out") for b, p in enumerate(pcbr_inst.bus_positions("sum"))],
            z_turn_base=pcbr_hi.z + 6,
            x_ret_start=pcbr_x_ret,
            bp=bp,
            pitch=ret_pitch,
            num_decks=ctx.return_decks,
        )
        ctx.register_sources(pcbr_ret, side="south")
        ctx.cursor_x = pcbr_x_ret + 8 * ret_pitch + 6

        # =========================================================================
        # 6. NextPC 4:1 Mux: compact single bus_mux4(8) or spacious 3 x BusMux2(8)
        # =========================================================================
        if cfg.alu_unified_core:
            ctx.place_mux_multi(
                "npc_mux4",
                unit=build_bus_mux4(8),
                bus_nets=[
                    ("a", [f"pc1_{b}" for b in range(8)]),
                    ("b", [f"pcbr_{b}" for b in range(8)]),
                    ("c", imm8_nets),
                    ("d", [f"alu_{b}" for b in range(8)]),
                ],
                sel0_net="npc_sel_0",
                sel1_net="npc_sel_1",
                out_prefix="next_pc",
            )
        else:
            ctx.place_mux2_8(
                "npc_m01",
                a_nets=[f"pc1_{b}" for b in range(8)],
                b_nets=[f"pcbr_{b}" for b in range(8)],
                sel_net="npc_sel_0",
                out_prefix="npc01",
            )
            ctx.place_mux2_8(
                "npc_m23",
                a_nets=imm8_nets,
                b_nets=[f"alu_{b}" for b in range(8)],
                sel_net="npc_sel_0",
                out_prefix="npc23",
            )
            ctx.place_mux2_8(
                "npc_top",
                a_nets=[f"npc01_{b}" for b in range(8)],
                b_nets=[f"npc23_{b}" for b in range(8)],
                sel_net="npc_sel_1",
                out_prefix="next_pc",
            )

    # =========================================================================
    # 7. RegisterFile (8x8, zero_reg=True)
    # =========================================================================
    rf_west_margin = 6 * col_clr + 6
    rf_inst, rf_lo, rf_hi = place_in_slot(
        m,
        build_register_file(8, 8, zero_reg=True, layout=cfg),
        slot_x=ctx.cursor_x + rf_west_margin,
        target_min_z=Z_MOD + 8,
        name="rf",
    )
    # waddr (y = 2) descends early so raddr1 (y = 7) and raddr2 (y = 14) pass cleanly above!
    for b, p in enumerate(rf_inst.bus_positions("waddr")):
        xd = bp.reserve_x(p.x)
        add_dest(f"inst_{9 + b}", xd)
        drop_south_input(
            m,
            x_dst=xd,
            target=p,
            net=f"bp_inst_{9 + b}",
            target_net=f"rf.wdec.a{b}",
            early_z_offset=10,
            y_bp=y_bp,
        )
    # Place the higher-Y read port on inner columns when descending from y_bp > 14,
    # or on outer columns when climbing from y_bp <= 14, so East turns never cross.
    if y_bp > 14:
        r2_inner_off, r1_inner_off = 0, 3 * col_clr
    else:
        r1_inner_off, r2_inner_off = 0, 3 * col_clr
    for b, p in enumerate(rf_inst.bus_positions("raddr2")):
        xd = bp.reserve_x(rf_lo.x - r2_inner_off - col_clr * (3 - b))
        add_dest(f"inst_{3 + b}", xd)
        drop_and_turn_south_input(
            m,
            x_dst=xd,
            target=p,
            net=f"bp_inst_{3 + b}",
            target_net=f"rf.rdec2.a{b}",
            z_turn=p.z - 2 - 2 * b,
            y_bp=y_bp,
        )
    for b, p in enumerate(rf_inst.bus_positions("raddr1")):
        xd = bp.reserve_x(rf_lo.x - r1_inner_off - col_clr * (3 - b))
        add_dest(f"inst_{6 + b}", xd)
        drop_and_turn_south_input(
            m,
            x_dst=xd,
            target=p,
            net=f"bp_inst_{6 + b}",
            target_net=f"rf.rdec1.a{b}",
            z_turn=p.z - 2 - 2 * b,
            y_bp=y_bp,
        )
    # wdata (y = 3) straight South
    for b, p in enumerate(rf_inst.bus_positions("wdata")):
        xd = bp.reserve_x(p.x)
        add_dest(f"wb_{b}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_wb_{b}", target_net=f"rf.wdata_{b}", y_bp=y_bp)
    # clk & we (y = 1, sdir = EAST)
    rf_clk_p = rf_inst.port_pos("clk")
    rf_we_p = rf_inst.port_pos("we")
    xd_rf_we = bp.reserve_x(rf_clk_p.x - 2 * col_clr)
    xd_rf_clk = bp.reserve_x(rf_clk_p.x - col_clr)
    add_dest("rf_we", xd_rf_we)
    add_dest("clk", xd_rf_clk)
    drop_side_input_along_z(
        m,
        x_dst=xd_rf_clk,
        target=rf_clk_p,
        sdir=Direction.EAST,
        net="bp_clk",
        target_net="rf.clk_we_and.in_a",
        y_bp=y_bp,
    )
    drop_side_input_along_z(
        m,
        x_dst=xd_rf_we,
        target=rf_we_p,
        sdir=Direction.EAST,
        net="bp_rf_we",
        target_net="rf.clk_we_and.in_b",
        y_bp=y_bp,
    )

    # Return rdata1 (y = 1, <= 2 decks so y <= 2 stays below rdata2 at y = 6), then rdata2!
    rd1_decks = min(2, ctx.return_decks)
    rf_rd1_ret = route_stacked_return(
        m,
        pins=[(p, f"rd1_{b}", f"rf.r1_bus_{b}") for b, p in enumerate(rf_inst.bus_positions("rdata1"))],
        z_turn_base=rf_hi.z + 6,
        x_ret_start=rf_hi.x + 4,
        bp=bp,
        pitch=ret_pitch,
        num_decks=rd1_decks,
    )
    ctx.register_sources(rf_rd1_ret, side="south")
    z_after_rd1 = rf_hi.z + 6 + ((8 + rd1_decks - 1) // rd1_decks) * ret_pitch + 4
    rf_rd2_ret = route_stacked_return(
        m,
        pins=[(p, f"rd2_{b}", f"rf.r2_bus_{b}") for b, p in enumerate(rf_inst.bus_positions("rdata2"))],
        z_turn_base=z_after_rd1 + 10,
        x_ret_start=rf_hi.x + 4 + 8 * ret_pitch,
        bp=bp,
        y_drop_start_z=z_after_rd1,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
    )
    ctx.register_sources(rf_rd2_ret, side="south")
    ctx.cursor_x = rf_hi.x + 4 + 16 * ret_pitch + 6


    ctx.rom_inst = rom_inst
    ctx.ctrl_inst = ctrl_inst
    ctx.pc_inst = pc_inst
    ctx.rf_inst = rf_inst
    ctx.halted_out_pos = halted_out_pos
    ctx.pc_ext_positions = pc_ext_positions
    ctx.imm_i_nets = imm_i_nets
    ctx.imm_s_nets = imm_s_nets
    ctx.imm8_nets = imm8_nets
