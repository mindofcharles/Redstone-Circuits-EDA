"""Complete 3D Minecraft Redstone implementation of the RedCore-8 CPU."""

from __future__ import annotations

from circuits.cpu8.hw.context import Cpu8BuildCtx, Cpu8LayoutInfo
from circuits.cpu8.hw.frontend import build_cpu8_frontend
from circuits.cpu8.hw.north_stage import build_cpu8_north_datapath
from circuits.lib.arithmetic import build_alu
from circuits.lib.layout import LayoutConfig, resolve_layout
from circuits.lib.memory import build_ram, build_register
from circuits.lib.mux import build_bus_mux2
from circuits.lib.mux_tree import build_bus_mux3, build_bus_mux4
from rsceda.hdl.backplane import BackplaneRouter
from rsceda.hdl.floorplan import (
    OverpassJogAllocator,
    allow_pin,
    drop_and_turn_south_input,
    drop_side_input_along_x,
    drop_side_input_along_z,
    drop_south_input,
    place_in_slot,
    route_stacked_return,
)
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def build_cpu8(
    program: list[int] | tuple[int, ...],
    *,
    ram_words: int = 16,
    rom_words: int | None = None,
    layout: LayoutConfig | str | None = None,
) -> tuple[Module, Cpu8LayoutInfo]:
    """Build the complete 3D Minecraft Redstone RedCore-8 CPU loaded with ``program``.

    External inputs:
    - ``clk`` (1-bit, ``signal_dir=NORTH``): system clock
    - ``rst`` (1-bit, ``signal_dir=NORTH``): synchronous reset

    External outputs:
    - ``pc`` (8-bit bus, ``signal_dir=SOUTH``): current program counter
    - ``io_out`` (8-bit bus, ``signal_dir=SOUTH``): latched ``OUT`` register value
    - ``halted`` (1-bit, ``signal_dir=SOUTH``): asserted when executing ``HALT``
    """
    if not program:
        raise ValueError("program must contain at least one 16-bit instruction")
    if ram_words < 2 or (ram_words & (ram_words - 1)) != 0:
        raise ValueError("ram_words must be a power of two >= 2")

    eff_rom_words = 2
    while eff_rom_words < len(program):
        eff_rom_words <<= 1
    if rom_words is not None:
        if rom_words < len(program) or (rom_words & (rom_words - 1)) != 0:
            raise ValueError("rom_words must be a power of two >= len(program)")
        eff_rom_words = rom_words
    if eff_rom_words > 256:
        raise ValueError("RedCore-8 supports at most 256 instructions")

    padded_prog = [w & 0xFFFF for w in program] + [0] * (eff_rom_words - len(program))
    rom_ab = eff_rom_words.bit_length() - 1
    ram_ab = ram_words.bit_length() - 1

    cfg = resolve_layout(layout)
    col_clr = cfg.backplane_col_clearance
    ret_pitch = cfg.backplane_return_pitch
    pair_bend = 1 if col_clr > 2 else 0

    dual_sided = cfg.dual_sided_floorplan and cfg.alu_unified_core and cfg.cpu8_backplane_floors >= 4
    z_north = -78 if dual_sided else None

    m = Module(f"redcore8_rom{eff_rom_words}_ram{ram_words}")
    bp = BackplaneRouter(
        m,
        z_south_edge=0,
        z_north_edge=z_north,
        y_base=0,
        col_clearance=col_clr,
        track_floors=cfg.cpu8_backplane_floors,
    )
    y_bp = bp.y_dst

    # All South modules sit South of z = Z_MOD; North modules sit North of z_north - Z_MOD_NORTH.
    Z_MOD = max(52, 2 * ram_ab + 40) if y_bp > 30 else max(40, 2 * ram_ab + 28)

    sources: dict[str, int] = {}
    src_sides: dict[str, str] = {}
    dests: dict[str, list[int]] = {}
    dest_sides: dict[str, list[str]] = {}

    # Reserve external clk and rst at far West (x = 0, x = 4).
    sources["clk"] = bp.reserve_x(0)
    src_sides["clk"] = "south"
    sources["rst"] = bp.reserve_x(4)
    src_sides["rst"] = "south"

    ctx = Cpu8BuildCtx(
        m=m,
        bp=bp,
        cfg=cfg,
        z_mod=Z_MOD,
        y_bp=y_bp,
        col_clr=col_clr,
        ret_pitch=ret_pitch,
        pair_bend=pair_bend,
        reg8_unit=build_register(8, layout=cfg),
        mux2_unit=build_bus_mux2(8, layout=cfg),
        sources=sources,
        src_sides=src_sides,
        dests=dests,
        dest_sides=dest_sides,
        cursor_x=12,
        dual_sided=dual_sided,
        z_north=z_north,
        z_mod_north=74 if y_bp > 30 else 64,
        north_cursor_x=12,
        jog_alloc=OverpassJogAllocator(z_first=z_north - 4) if z_north is not None else None,
        return_decks=4 if cfg.alu_unified_core else 1,
    )
    add_dest = ctx.add_dest
    build_cpu8_frontend(ctx, padded_prog=padded_prog, rom_ab=rom_ab)
    reg8_unit = ctx.reg8_unit
    assert ctx.rom_inst is not None and ctx.ctrl_inst is not None
    assert ctx.pc_inst is not None and ctx.rf_inst is not None and ctx.halted_out_pos is not None
    rom_inst = ctx.rom_inst
    ctrl_inst = ctx.ctrl_inst
    pc_inst = ctx.pc_inst
    rf_inst = ctx.rf_inst
    halted_out_pos = ctx.halted_out_pos
    pc_ext_positions = ctx.pc_ext_positions
    imm_i_nets = ctx.imm_i_nets
    imm_s_nets = ctx.imm_s_nets
    imm8_nets = ctx.imm8_nets

    if not dual_sided:
        # 8. ALUB 3:1 Mux on South side
        if cfg.alu_unified_core:
            ctx.place_mux_multi(
                "alub_mux3",
                unit=build_bus_mux3(8),
                bus_nets=[
                    ("a", [f"rd2_{b}" for b in range(8)]),
                    ("b", imm_i_nets),
                    ("c", imm_s_nets),
                ],
                sel0_net="alu_b_sel_0",
                sel1_net="alu_b_sel_1",
                out_prefix="alu_b",
            )
        else:
            ctx.place_mux2_8(
                "alub_m01",
                a_nets=[f"rd2_{b}" for b in range(8)],
                b_nets=imm_i_nets,
                sel_net="alu_b_sel_0",
                out_prefix="alub01",
            )
            ctx.place_mux2_8(
                "alub_top",
                a_nets=[f"alub01_{b}" for b in range(8)],
                b_nets=imm_s_nets,
                sel_net="alu_b_sel_1",
                out_prefix="alu_b",
            )

    # 9. ALU (8-bit, 10 RV32I ops, rot_cw=1) sits on South side alongside ctrl/rf/ram
    alu_west_margin = 12
    alu_inst, alu_lo, alu_hi = place_in_slot(
        m,
        build_alu(8, layout=cfg),
        slot_x=ctx.cursor_x + alu_west_margin,
        target_min_z=Z_MOD,
        rot_cw=1,
        name="alu",
    )
    for b, (pa, pb) in enumerate(zip(alu_inst.bus_positions("a"), alu_inst.bus_positions("b"))):
        xda = bp.reserve_x(pa.x + pair_bend)
        xdb = bp.reserve_x(pb.x - pair_bend)
        add_dest(f"rd1_{b}", xda)
        add_dest(f"alu_b_{b}", xdb)
        drop_south_input(
            m,
            x_dst=xda,
            target=pa,
            net=f"bp_rd1_{b}",
            target_net=f"alu.alu_a_{b}",
            early_z_offset=max(0, pa.z - alu_lo.z + 2),
            y_bp=y_bp,
        )
        drop_south_input(
            m,
            x_dst=xdb,
            target=pb,
            net=f"bp_alu_b_{b}",
            target_net=f"alu.alu_b_{b}",
            early_z_offset=max(0, pb.z - alu_lo.z + 2),
            y_bp=y_bp,
        )
    for b, p in enumerate(alu_inst.bus_positions("op")):
        xd = bp.reserve_x(alu_hi.x + col_clr + col_clr * b)
        add_dest(f"alu_op_{b}", xd)
        drop_side_input_along_z(
            m, x_dst=xd, target=p, sdir=Direction.WEST, net=f"bp_alu_op_{b}", target_net=f"alu.op_dec.a{b}", y_bp=y_bp
        )
    p_az = alu_inst.port_pos("zero")
    x_az_ret = bp.reserve_x(min(alu_lo.x - 4, p_az.x - 8))
    az_net = "bp_alu_zero"
    allow_pin(m, az_net, p_az, "alu.alu_flag_zero")
    m.set_block((p_az.x - 1, 3, p_az.z), Block.glass())
    m.set_block((p_az.x - 1, 4, p_az.z), Block.repeater(Direction.WEST, delay=1), net=az_net)
    for s in range(4):
        sx = p_az.x - 2 - s
        sy = 4 - s
        m.set_block((sx, sy - 1, p_az.z), Block.solid(), net=az_net, allow_shared_solid=True)
        m.set_block((sx, sy, p_az.z), Block.dust(), net=az_net)
    m.set_block((p_az.x - 6, -1, p_az.z), Block.solid(), allow_shared_solid=True)
    m.set_block((p_az.x - 6, 0, p_az.z), Block.dust(), net=az_net)
    m.set_block((p_az.x - 7, -1, p_az.z), Block.solid(), allow_shared_solid=True)
    m.set_block((p_az.x - 7, 0, p_az.z), Block.repeater(Direction.WEST, delay=1), net=az_net)
    if (p_az.x - 8) >= x_az_ret:
        route_straight(
            m,
            (p_az.x - 8, 0, p_az.z),
            Direction.WEST,
            (p_az.x - 8) - x_az_ret,
            repeater_interval=10,
            net=az_net,
        )
    m.set_block((x_az_ret, -1, p_az.z - 1), Block.solid(), allow_shared_solid=True)
    m.set_block((x_az_ret, 0, p_az.z - 1), Block.repeater(Direction.NORTH, delay=1), net=az_net)
    route_straight(
        m,
        (x_az_ret, 0, p_az.z - 2),
        Direction.NORTH,
        (p_az.z - 2) - 1,
        repeater_interval=10,
        net=az_net,
    )
    ctx.register_sources({"alu_zero": x_az_ret}, side="south")

    alu_res_x_start = alu_hi.x + col_clr + 4 * col_clr + 2
    alu_res_ret = route_stacked_return(
        m,
        pins=[(p, f"alu_{b}", f"alu.alu_out_{b}") for b, p in enumerate(alu_inst.bus_positions("result"))],
        z_turn_base=alu_hi.z + 6,
        x_ret_start=alu_res_x_start,
        bp=bp,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
    )
    ctx.register_sources(alu_res_ret, side="south")
    ctx.alu_inst = alu_inst
    ctx.cursor_x = alu_res_x_start + 8 * ret_pitch + 6

    # =========================================================================
    # 10. Data RAM (ram_words x 8)
    # =========================================================================
    ram_west_margin = ram_ab * col_clr + 6
    ram_inst, ram_lo, ram_hi = place_in_slot(
        m,
        build_ram(ram_words, 8, layout=cfg),
        slot_x=ctx.cursor_x + ram_west_margin,
        target_min_z=Z_MOD + 8,
        name="ram",
    )
    ram_early = 2 * ram_ab + 4
    for b, p in enumerate(ram_inst.bus_positions("waddr")):
        xd = bp.reserve_x(p.x)
        add_dest(f"alu_{b}", xd)
        drop_south_input(
            m, x_dst=xd, target=p, net=f"bp_alu_{b}", target_net=f"ram.wdec.a{b}", early_z_offset=ram_early, y_bp=y_bp
        )
    for b, p in enumerate(ram_inst.bus_positions("raddr")):
        xd = bp.reserve_x(ram_lo.x - col_clr * (ram_ab - b))
        add_dest(f"alu_{b}", xd)
        drop_and_turn_south_input(
            m,
            x_dst=xd,
            target=p,
            net=f"bp_alu_{b}",
            target_net=f"ram.rdec1.a{b}",
            z_turn=p.z - 2 - 2 * b,
            y_bp=y_bp,
        )
    for b, p in enumerate(ram_inst.bus_positions("wdata")):
        xd = bp.reserve_x(p.x)
        add_dest(f"rd2_{b}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_rd2_{b}", target_net=f"ram.wdata_{b}", y_bp=y_bp)

    ram_clk_p = ram_inst.port_pos("clk")
    ram_we_p = ram_inst.port_pos("we")
    xd_ram_we = bp.reserve_x(ram_clk_p.x - 2 * col_clr)
    xd_ram_clk = bp.reserve_x(ram_clk_p.x - col_clr)
    add_dest("ram_we", xd_ram_we)
    add_dest("clk", xd_ram_clk)
    drop_side_input_along_z(
        m,
        x_dst=xd_ram_clk,
        target=ram_clk_p,
        sdir=Direction.EAST,
        net="bp_clk",
        target_net="ram.clk_we_and.in_a",
        y_bp=y_bp,
    )
    drop_side_input_along_z(
        m,
        x_dst=xd_ram_we,
        target=ram_we_p,
        sdir=Direction.EAST,
        net="bp_ram_we",
        target_net="ram.clk_we_and.in_b",
        y_bp=y_bp,
    )

    ram_ret = route_stacked_return(
        m,
        pins=[(p, f"ram_{b}", f"ram.r1_bus_{b}") for b, p in enumerate(ram_inst.bus_positions("rdata"))],
        z_turn_base=ram_hi.z + 6,
        x_ret_start=ram_hi.x + 4,
        bp=bp,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
    )
    ctx.register_sources(ram_ret, side="south")
    ctx.cursor_x = ram_hi.x + 4 + 8 * ret_pitch + 6

    if not dual_sided:
        # 11. WB 4:1 Mux on South side
        if cfg.alu_unified_core:
            ctx.place_mux_multi(
                "wb_mux4",
                unit=build_bus_mux4(8),
                bus_nets=[
                    ("a", [f"alu_{b}" for b in range(8)]),
                    ("b", [f"ram_{b}" for b in range(8)]),
                    ("c", imm8_nets),
                    ("d", [f"pc1_{b}" for b in range(8)]),
                ],
                sel0_net="wb_sel_0",
                sel1_net="wb_sel_1",
                out_prefix="wb",
            )
        else:
            ctx.place_mux2_8(
                "wb_m01",
                a_nets=[f"alu_{b}" for b in range(8)],
                b_nets=[f"ram_{b}" for b in range(8)],
                sel_net="wb_sel_0",
                out_prefix="wb01",
            )
            ctx.place_mux2_8(
                "wb_m23",
                a_nets=imm8_nets,
                b_nets=[f"pc1_{b}" for b in range(8)],
                sel_net="wb_sel_0",
                out_prefix="wb23",
            )
            ctx.place_mux2_8(
                "wb_top",
                a_nets=[f"wb01_{b}" for b in range(8)],
                b_nets=[f"wb23_{b}" for b in range(8)],
                sel_net="wb_sel_1",
                out_prefix="wb",
            )

    # =========================================================================
    # 12. OUT Register (8-bit, rot_cw=1) -> external io_out bus
    # =========================================================================
    out_inst, out_lo, out_hi = place_in_slot(
        m, reg8_unit, slot_x=ctx.cursor_x + (col_clr + 4), target_min_z=Z_MOD, rot_cw=1, name="out_reg"
    )
    for b, p in enumerate(out_inst.bus_positions("d")):
        xd = bp.reserve_x(p.x)
        add_dest(f"rd1_{b}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_rd1_{b}", target_net=f"out_reg.d_{b}", y_bp=y_bp)
    out_rst_p = out_inst.port_pos("rst")
    out_we_p = out_inst.port_pos("we")
    out_clk_p = out_inst.port_pos("clk")
    xd_out_clk = bp.reserve_x(out_clk_p.x - 4)
    xd_out_rst = bp.reserve_x(out_rst_p.x)
    xd_out_we = bp.reserve_x(out_we_p.x + pair_bend)
    add_dest("clk", xd_out_clk)
    add_dest("rst", xd_out_rst)
    add_dest("out_we", xd_out_we)
    drop_south_input(m, x_dst=xd_out_rst, target=out_rst_p, net="bp_rst", target_net="out_reg.rst_in", y_bp=y_bp)
    drop_south_input(
        m, x_dst=xd_out_we, target=out_we_p, net="bp_out_we", target_net="out_reg.ctrl_or.in_a", y_bp=y_bp
    )
    drop_south_input(
        m,
        x_dst=xd_out_clk,
        target=Vec3(xd_out_clk, 1, out_clk_p.z - 1),
        net="bp_clk",
        target_net="bp_clk",
        y_bp=y_bp,
    )
    m.set_block((xd_out_clk, 0, out_clk_p.z - 1), Block.solid(), allow_shared_solid=True)
    m.set_block((xd_out_clk, 1, out_clk_p.z - 1), Block.dust(), net="bp_clk")
    m.set_block((xd_out_clk + 1, 0, out_clk_p.z - 1), Block.solid(), allow_shared_solid=True)
    m.set_block((xd_out_clk + 1, 1, out_clk_p.z - 1), Block.repeater(Direction.EAST, delay=1), net="bp_clk")
    for xj in range(xd_out_clk + 2, out_clk_p.x + 1):
        m.set_block((xj, 0, out_clk_p.z - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xj, 1, out_clk_p.z - 1), Block.dust(), net="bp_clk")
    allow_pin(m, "bp_clk", out_clk_p)

    # Place North-side datapath after ALL South-side slots have reserved their columns!
    if dual_sided:
        build_cpu8_north_datapath(ctx)
    assert ctx.alu_inst is not None
    alu_inst = ctx.alu_inst

    # =========================================================================
    # 13. Build all Backplane tracks with multi-floor Left-Edge interval packing!
    # =========================================================================
    pack_specs: list[tuple[str, int, list[int], str, list[str] | None, bool]] = []
    for bp_name, src_x in sources.items():
        dlist = dests.get(bp_name)
        if not dlist:
            continue
        is_excl = bp_name == "clk"
        s_side = src_sides.get(bp_name, "south")
        d_sides = dest_sides.get(bp_name) if dual_sided else None
        pack_specs.append((bp_name, src_x, dlist, s_side, d_sides, is_excl))
    bp.route_packed(pack_specs)

    # Expose top-level external ports
    m.add_port("clk", Vec3(sources["clk"], 0, 0), PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_port("rst", Vec3(sources["rst"], 0, 0), PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_bus("pc", pc_ext_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("io_out", out_inst.bus_positions("q"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("halted", halted_out_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)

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
    )
    return m, info
