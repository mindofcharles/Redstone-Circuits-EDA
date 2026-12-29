"""North-side 3D datapath slots for dual-sided compact RedCore-8 floorplans."""

from __future__ import annotations

from circuits.cpu8.hw.context import Cpu8BuildCtx
from circuits.lib.arithmetic import build_ripple_carry_adder
from circuits.lib.mux_tree import build_bus_mux3, build_bus_mux4
from rsceda.hdl.floorplan import (
    alloc_north_module_pins,
    allow_pin,
    drop_north_input,
    find_low_congestion_x,
    place_in_north_slot,
    route_stacked_north_return,
)
from rsceda.sim.types import Block


def build_cpu8_north_datapath(ctx: Cpu8BuildCtx) -> None:
    """Place shallow datapath modules (PC+1, PC+imm_s, NextPC 4:1, ALUB 3:1, WB 4:1) on the North side."""
    m = ctx.m
    bp = ctx.bp
    cfg = ctx.cfg
    assert ctx.z_north is not None and ctx.jog_alloc is not None
    z_bp = ctx.z_north
    z_max_mod = z_bp - ctx.z_mod_north
    y_bp = ctx.y_bp
    col_clr = ctx.col_clr
    ret_pitch = ctx.ret_pitch
    imm_i_nets = ctx.imm_i_nets
    imm_s_nets = ctx.imm_s_nets
    imm8_nets = ctx.imm8_nets

    mux3_8 = build_bus_mux3(8)
    mux4_8 = build_bus_mux4(8)

    # 1. PC+1 Adder (8-bit, rot_cw=3 -> inputs/outputs face NORTH)
    adder8_unit = build_ripple_carry_adder(8, layout=cfg)
    pc1_slot_x = find_low_congestion_x(bp, ctx.north_cursor_x + col_clr, 38, max_conflicts=3)
    pc1_inst, pc1_lo, pc1_hi = place_in_north_slot(
        m, adder8_unit, slot_x=pc1_slot_x, target_max_z=z_max_mod, rot_cw=3, name="pc1_add"
    )
    pc1_a_pins = pc1_inst.bus_positions("a")
    pc1_allocs, pc1_max_xd = alloc_north_module_pins(bp, ctx.jog_alloc, [p.x for p in pc1_a_pins])
    for b, (p, (xd, zb)) in enumerate(zip(pc1_a_pins, pc1_allocs)):
        ctx.add_dest(f"pc_{b}", xd, side="north")
        drop_north_input(
            m,
            x_dst=xd,
            target=p,
            net=f"bp_pc_{b}",
            target_net=f"pc1_add.fa{b}.a_in",
            z_bp=z_bp,
            y_bp=y_bp,
            z_bend=zb,
            early_z_offset=max(6, pc1_hi.z - p.z + 2),
        )
    pc1_cin = pc1_inst.port_pos("cin")
    m.set_block((pc1_cin.x, pc1_cin.y, pc1_cin.z + 1), Block.redstone_block(), net="pc1_const_one")
    allow_pin(m, "pc1_const_one", pc1_cin)

    pc1_ret, last_x = route_stacked_north_return(
        m,
        pins=[(p, f"pc1_{b}", f"pc1_add.fa{b}.sum_out") for b, p in enumerate(pc1_inst.bus_positions("sum"))],
        z_turn_base=pc1_lo.z - 6,
        x_ret_start=max(pc1_hi.x, pc1_max_xd) + 4,
        bp=bp,
        z_bp=z_bp,
        pitch=ret_pitch,
        num_decks=4,
    )
    ctx.register_sources(pc1_ret, side="north")
    ctx.north_cursor_x = max(pc1_hi.x, pc1_max_xd, last_x) + 6

    # 2. PC+imm_s Branch Adder (8-bit, rot_cw=3)
    pcbr_slot_x = find_low_congestion_x(bp, ctx.north_cursor_x + col_clr, 38, max_conflicts=3)
    pcbr_inst, pcbr_lo, pcbr_hi = place_in_north_slot(
        m, adder8_unit, slot_x=pcbr_slot_x, target_max_z=z_max_mod, rot_cw=3, name="pcbr_add"
    )
    pcbr_specs = []
    for b, (pa, pb) in enumerate(zip(pcbr_inst.bus_positions("a"), pcbr_inst.bus_positions("b"))):
        pcbr_specs.append((pa, f"pc_{b}", f"pcbr_add.fa{b}.a_in"))
        pcbr_specs.append((pb, imm_s_nets[b], f"pcbr_add.fa{b}.b_in"))
    pcbr_allocs, pcbr_max_xd = alloc_north_module_pins(bp, ctx.jog_alloc, [p.x for p, _, _ in pcbr_specs])
    for (p, net_name, tnet), (xd, zb) in zip(pcbr_specs, pcbr_allocs):
        ctx.add_dest(net_name, xd, side="north")
        drop_north_input(
            m,
            x_dst=xd,
            target=p,
            net=f"bp_{net_name}",
            target_net=tnet,
            z_bp=z_bp,
            y_bp=y_bp,
            z_bend=zb,
            early_z_offset=max(6, pcbr_hi.z - p.z + 2),
        )
    pcbr_ret, last_x = route_stacked_north_return(
        m,
        pins=[(p, f"pcbr_{b}", f"pcbr_add.fa{b}.sum_out") for b, p in enumerate(pcbr_inst.bus_positions("sum"))],
        z_turn_base=pcbr_lo.z - 6,
        x_ret_start=max(pcbr_hi.x, pcbr_max_xd) + 4,
        bp=bp,
        z_bp=z_bp,
        pitch=ret_pitch,
        num_decks=4,
    )
    ctx.register_sources(pcbr_ret, side="north")
    ctx.north_cursor_x = max(pcbr_hi.x, pcbr_max_xd, last_x) + 6

    # 3. Direct 4:1 NextPC Mux (eliminates npc01 & npc23 intermediate return tracks!)
    ctx.place_mux_multi_north(
        "npc_mux4",
        unit=mux4_8,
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

    # 4. Direct 3:1 ALUB Mux (eliminates alub01 intermediate return tracks!)
    ctx.place_mux_multi_north(
        "alub_mux3",
        unit=mux3_8,
        bus_nets=[
            ("a", [f"rd2_{b}" for b in range(8)]),
            ("b", imm_i_nets),
            ("c", imm_s_nets),
        ],
        sel0_net="alu_b_sel_0",
        sel1_net="alu_b_sel_1",
        out_prefix="alu_b",
    )

    # 5. Direct 4:1 WB Mux (eliminates wb01 & wb23 intermediate return tracks!)
    ctx.place_mux_multi_north(
        "wb_mux4",
        unit=mux4_8,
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
