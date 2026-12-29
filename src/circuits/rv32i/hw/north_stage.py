"""North-side 3D datapath slots for dual-sided compact RV32I floorplans."""

from __future__ import annotations

from circuits.rv32i.hw.context import Rv32iBuildCtx
from rsceda.hdl.floorplan import (
    alloc_north_module_pins,
    allow_pin,
    drop_north_input,
    drop_north_side_input_along_z,
    find_low_congestion_x,
    place_in_north_slot,
    route_stacked_north_return,
)
from rsceda.sim.types import Block, Direction, Vec3


def _place_alua_cascade_north(ctx: Rv32iBuildCtx) -> None:
    """Cascade alua_m01 -> alua_top directly on the North side (zero alua01 backplane tracks)."""
    m = ctx.m
    bp = ctx.bp
    assert ctx.z_north is not None and ctx.jog_alloc is not None
    z_bp = ctx.z_north
    z_max_mod = z_bp - ctx.z_mod_north
    y_bp = ctx.y_bp
    col_clr = ctx.col_clr
    ret_pitch = ctx.ret_pitch

    slot_x = find_low_congestion_x(bp, ctx.north_cursor_x + 2 * col_clr + 6, 128, max_conflicts=14)
    m01_inst, m01_lo, m01_hi = place_in_north_slot(
        m, ctx.mux2_32, slot_x=slot_x, target_max_z=z_max_mod, rot_cw=3, name="alua_m01"
    )
    top_inst, top_lo, top_hi = place_in_north_slot(
        m, ctx.mux2_32, slot_x=slot_x, target_max_z=m01_lo.z - 2, rot_cw=3, name="alua_top"
    )

    # Wire alua_m01 a=rd1[0..31], b=pc[0..31] from North backplane.
    specs: list[tuple[Vec3, str]] = []
    for b, (pa, pb) in enumerate(zip(m01_inst.bus_positions("a"), m01_inst.bus_positions("b"))):
        specs.append((pa, f"rd1_{b}"))
        specs.append((pb, f"pc_{b}"))
    allocs, max_xd = alloc_north_module_pins(bp, ctx.jog_alloc, [p.x for p, _ in specs])
    for (p_pin, net_name), (xd, zb) in zip(specs, allocs):
        ctx.add_dest(net_name, xd, side="north")
        drop_north_input(
            m,
            x_dst=xd,
            target=p_pin,
            net=f"bp_{net_name}",
            target_net="",
            z_bp=z_bp,
            y_bp=y_bp,
            z_bend=zb,
        )

    # Direct North repeaters connecting alua_m01.out[b] straight into alua_top.a[b]!
    for b, (p_out, p_in) in enumerate(zip(m01_inst.bus_positions("out"), top_inst.bus_positions("a"))):
        assert p_out.x == p_in.x and p_out.y == p_in.y and p_out.z - 2 == p_in.z
        bridge_net = f"alua_cas_{b}"
        m.set_block((p_out.x, 0, p_out.z - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((p_out.x, 1, p_out.z - 1), Block.repeater(Direction.NORTH, delay=1), net=bridge_net)
        allow_pin(m, bridge_net, p_out)
        allow_pin(m, bridge_net, p_in)

    # Wire sel pins on West face (innermost column goes to Southmost sel = m01.sel, outer to top.sel).
    p_sel0 = m01_inst.port_pos("sel")
    p_sel1 = top_inst.port_pos("sel")
    xd_sel0 = bp.alloc_x_west(m01_lo.x - col_clr)
    xd_sel1 = bp.alloc_x_west(xd_sel0 - col_clr)
    ctx.add_dest("alu_a_sel_0", xd_sel0, side="north")
    ctx.add_dest("alu_a_sel_1", xd_sel1, side="north")
    drop_north_side_input_along_z(
        m,
        x_dst=xd_sel0,
        target=p_sel0,
        sdir=Direction.EAST,
        net="bp_alu_a_sel_0",
        target_net="",
        z_bp=z_bp,
        y_bp=y_bp,
    )
    drop_north_side_input_along_z(
        m,
        x_dst=xd_sel1,
        target=p_sel1,
        sdir=Direction.EAST,
        net="bp_alu_a_sel_1",
        target_net="",
        z_bp=z_bp,
        y_bp=y_bp,
    )

    ret, last_x = route_stacked_north_return(
        m,
        pins=[(p, f"alu_a_{b}", "") for b, p in enumerate(top_inst.bus_positions("out"))],
        z_turn_base=top_lo.z - 6,
        x_ret_start=max(top_hi.x, max_xd) + 4,
        bp=bp,
        z_bp=z_bp,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
        use_free_x=True,
    )
    ctx.register_sources(ret, side="north")
    ctx.north_cursor_x = max(top_hi.x, max_xd, last_x) + 6


def build_rv32i_north_datapath(ctx: Rv32iBuildCtx, *, has_rodata: bool) -> None:
    """Place all shallow RV32I datapath muxes and PC adders on the North side of the backplane."""
    m = ctx.m
    bp = ctx.bp
    assert ctx.z_north is not None and ctx.jog_alloc is not None
    z_bp = ctx.z_north
    z_max_mod = z_bp - ctx.z_mod_north
    y_bp = ctx.y_bp
    col_clr = ctx.col_clr
    ret_pitch = ctx.ret_pitch

    # 1. Optional RAM/DROM mux
    if has_rodata:
        ctx.place_mux2_32_north(
            "mem_src_mux",
            a_nets=[f"ram_raw_{b}" for b in range(32)],
            b_nets=[f"drom_{b}" for b in range(32)],
            sel_net="rodata_sel",
            out_prefix="mem_raw",
        )

    # 2. Direct 3:1 WB Mux (eliminates wb01 intermediate tracks!)
    ctx.place_mux3_32_north(
        "wb_mux3",
        a_nets=[f"alu_{b}" for b in range(32)],
        b_nets=[f"load_{b}" for b in range(32)],
        c_nets=[f"pc4_{b}" for b in range(32)],
        sel0_net="wb_sel_0",
        sel1_net="wb_sel_1",
        out_prefix="wb",
    )

    # 3. ALUB Mux + Direct-Cascaded ALUA 3:1 Mux
    ctx.place_mux2_32_north(
        "alub_mux",
        a_nets=[f"rd2_{b}" for b in range(32)],
        b_nets=[f"imm_{b}" for b in range(32)],
        sel_net="alu_b_sel",
        out_prefix="alu_b",
    )
    _place_alua_cascade_north(ctx)

    # 4. PC+imm Adder (32-bit, rot_cw=3)
    pcimm_slot_x = find_low_congestion_x(bp, ctx.north_cursor_x + col_clr, 134, max_conflicts=12)
    pcimm_inst, pcimm_lo, pcimm_hi = place_in_north_slot(
        m, ctx.adder32_unit, slot_x=pcimm_slot_x, target_max_z=z_max_mod, rot_cw=3, name="pcimm_add"
    )
    pcimm_specs: list[tuple[Vec3, str]] = []
    for b, (pa, pb) in enumerate(zip(pcimm_inst.bus_positions("a"), pcimm_inst.bus_positions("b"))):
        pcimm_specs.append((pa, f"pc_{b}"))
        pcimm_specs.append((pb, f"imm_{b}"))
    pcimm_allocs, pcimm_max_xd = alloc_north_module_pins(bp, ctx.jog_alloc, [p.x for p, _ in pcimm_specs])
    for (p_pin, net_name), (xd, zb) in zip(pcimm_specs, pcimm_allocs):
        ctx.add_dest(net_name, xd, side="north")
        drop_north_input(
            m,
            x_dst=xd,
            target=p_pin,
            net=f"bp_{net_name}",
            target_net="",
            z_bp=z_bp,
            y_bp=y_bp,
            z_bend=zb,
            early_z_offset=max(6, pcimm_hi.z - p_pin.z + 2),
        )
    pcimm_ret, last_x = route_stacked_north_return(
        m,
        pins=[(p, f"pcimm_{b}", "") for b, p in enumerate(pcimm_inst.bus_positions("sum"))],
        z_turn_base=pcimm_lo.z - 6,
        x_ret_start=max(pcimm_hi.x, pcimm_max_xd) + 4,
        bp=bp,
        z_bp=z_bp,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
        use_free_x=True,
    )
    ctx.register_sources(pcimm_ret, side="north")
    ctx.north_cursor_x = max(pcimm_hi.x, pcimm_max_xd, last_x) + 6

    # 5. Direct 3:1 NextPC Mux (eliminates npc01 intermediate tracks!)
    ctx.place_mux3_32_north(
        "npc_mux3",
        a_nets=[f"pc4_{b}" for b in range(32)],
        b_nets=[f"pcimm_{b}" for b in range(32)],
        c_nets=[None] + [f"alu_{b}" for b in range(1, 32)],
        sel0_net="npc_sel_0",
        sel1_net="npc_sel_1",
        out_prefix="next_pc",
    )

    # 6. PC+4 Adder (32-bit, rot_cw=3, b = constant 4 via REDSTONE_BLOCK at b[2])
    pc4_slot_x = find_low_congestion_x(bp, ctx.north_cursor_x + col_clr, 134, max_conflicts=12)
    pc4_inst, pc4_lo, pc4_hi = place_in_north_slot(
        m, ctx.adder32_unit, slot_x=pc4_slot_x, target_max_z=z_max_mod, rot_cw=3, name="pc4_add"
    )
    pc4_a_pins = pc4_inst.bus_positions("a")
    pc4_allocs, pc4_max_xd = alloc_north_module_pins(bp, ctx.jog_alloc, [p.x for p in pc4_a_pins])
    for b, (p_pin, (xd, zb)) in enumerate(zip(pc4_a_pins, pc4_allocs)):
        ctx.add_dest(f"pc_{b}", xd, side="north")
        drop_north_input(
            m,
            x_dst=xd,
            target=p_pin,
            net=f"bp_pc_{b}",
            target_net="",
            z_bp=z_bp,
            y_bp=y_bp,
            z_bend=zb,
            early_z_offset=max(6, pc4_hi.z - p_pin.z + 2),
        )
    b2_p = pc4_inst.bus_positions("b")[2]
    m.set_block((b2_p.x, 0, b2_p.z + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((b2_p.x, 1, b2_p.z + 1), Block.repeater(Direction.NORTH, delay=1), net="pc4_const4")
    m.set_block((b2_p.x, 1, b2_p.z + 2), Block.redstone_block(), net="pc4_const4")
    allow_pin(m, "pc4_const4", b2_p)

    pc4_ret, last_x = route_stacked_north_return(
        m,
        pins=[(p, f"pc4_{b}", "") for b, p in enumerate(pc4_inst.bus_positions("sum"))],
        z_turn_base=pc4_lo.z - 6,
        x_ret_start=max(pc4_hi.x, pc4_max_xd) + 4,
        bp=bp,
        z_bp=z_bp,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
        use_free_x=True,
    )
    ctx.register_sources(pc4_ret, side="north")
    ctx.north_cursor_x = max(pc4_hi.x, pc4_max_xd, last_x) + 6
