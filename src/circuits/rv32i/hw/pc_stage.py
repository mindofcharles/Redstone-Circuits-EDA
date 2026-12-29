"""PC cluster stage (PC+imm, PC register with 0x80000000 reset, NextPC mux, PC+4) for RV32I."""

from __future__ import annotations

from circuits.rv32i.hw.context import Rv32iBuildCtx, _wire_register_ctrl
from rsceda.hdl.floorplan import (
    allow_pin,
    drop_south_input,
    place_in_slot,
    route_stacked_return,
)
from rsceda.hdl.module import PlacedInstance
from rsceda.sim.types import Block, Direction, Vec3


def build_rv32i_pc_cluster(ctx: Rv32iBuildCtx) -> tuple[PlacedInstance, tuple[Vec3, ...]]:
    """Place and wire PC+imm, PC Register (reset=0x80000000), NextPC muxes, and PC+4."""
    m = ctx.m
    bp = ctx.bp
    Z_MOD = ctx.z_mod
    y_bp = ctx.y_bp
    col_clr = ctx.col_clr
    ret_pitch = ctx.ret_pitch
    pair_bend = ctx.pair_bend
    sources = ctx.sources
    add_dest = ctx.add_dest

    if not ctx.dual_sided:
        pcimm_inst, pcimm_lo, pcimm_hi = place_in_slot(
            m, ctx.adder32_unit, slot_x=ctx.cursor_x + col_clr, target_min_z=Z_MOD, rot_cw=1, name="pcimm_add"
        )
        for b, (pa, pb) in enumerate(zip(pcimm_inst.bus_positions("a"), pcimm_inst.bus_positions("b"))):
            xda = bp.reserve_x(pa.x + pair_bend)
            xdb = bp.reserve_x(pb.x - pair_bend)
            add_dest(f"pc_{b}", xda)
            add_dest(f"imm_{b}", xdb)
            drop_south_input(
                m,
                x_dst=xda,
                target=pa,
                net=f"bp_pc_{b}",
                target_net="",
                early_z_offset=max(6, pa.z - pcimm_lo.z + 2),
                y_bp=y_bp,
            )
            drop_south_input(
                m,
                x_dst=xdb,
                target=pb,
                net=f"bp_imm_{b}",
                target_net="",
                early_z_offset=max(6, pb.z - pcimm_lo.z + 2),
                y_bp=y_bp,
            )
        pcimm_x_ret = pcimm_hi.x + (col_clr + 2 if pair_bend else 4)
        pcimm_ret = route_stacked_return(
            m,
            pins=[(p, f"pcimm_{b}", "") for b, p in enumerate(pcimm_inst.bus_positions("sum"))],
            z_turn_base=pcimm_hi.z + 6,
            x_ret_start=pcimm_x_ret,
            bp=bp,
            pitch=ret_pitch,
            num_decks=ctx.return_decks,
        )
        ctx.register_sources(pcimm_ret, side="south")
        ctx.cursor_x = pcimm_x_ret + 32 * ret_pitch + 6

    pc_inst, _, pc_hi = place_in_slot(
        m,
        ctx.reg32_unit,
        slot_x=ctx.cursor_x + (col_clr + 4),
        target_min_z=Z_MOD,
        rot_cw=1,
        name="pc",
    )
    pc_d_pins = pc_inst.bus_positions("d")
    for b in range(31):
        p = pc_d_pins[b]
        xd = bp.reserve_x(p.x)
        add_dest(f"next_pc_{b}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_next_pc_{b}", target_net="", y_bp=y_bp)
    p31 = pc_d_pins[31]
    xd31 = bp.reserve_x(p31.x)
    add_dest("next_pc_31", xd31)
    drop_south_input(
        m,
        x_dst=xd31,
        target=Vec3(p31.x, 1, p31.z - 3),
        net="bp_next_pc_31",
        target_net="pc_d31_in",
        y_bp=y_bp,
    )
    m.set_block((p31.x, 0, p31.z - 3), Block.solid(), allow_shared_solid=True)
    m.set_block((p31.x, 1, p31.z - 3), Block.target(), net="pc_d31_in")
    m.set_block((p31.x, 0, p31.z - 2), Block.solid(), allow_shared_solid=True)
    m.set_block((p31.x, 1, p31.z - 2), Block.torch(Direction.NORTH), net="pc_d31_inv")
    m.set_block((p31.x, 0, p31.z - 1), Block.solid(), allow_shared_solid=True)
    m.set_block((p31.x, 1, p31.z - 1), Block.repeater(Direction.SOUTH, delay=1), net="pc_d31_inv")
    allow_pin(m, "pc_d31_inv", p31)

    _wire_register_ctrl(m, bp, pc_inst, we_net="pc_we", add_dest=add_dest)

    pc_q_pins = list(pc_inst.bus_positions("q"))
    q31 = pc_q_pins[31]
    m.set_block((q31.x, 0, q31.z + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((q31.x, 1, q31.z + 1), Block.target(), net="pc_q31_raw")
    allow_pin(m, "pc_q31_raw", q31)
    m.set_block((q31.x, 0, q31.z + 2), Block.solid(), allow_shared_solid=True)
    m.set_block((q31.x, 1, q31.z + 2), Block.torch(Direction.NORTH), net="pc_q31_inv")
    m.set_block((q31.x, 0, q31.z + 3), Block.solid(), allow_shared_solid=True)
    m.set_block((q31.x, 1, q31.z + 3), Block.dust(), net="pc_q31_inv")
    pc_q_pins[31] = Vec3(q31.x, 1, q31.z + 3)

    pc_ret = route_stacked_return(
        m,
        pins=[(p, f"pc_{b}", "") for b, p in enumerate(pc_q_pins)],
        z_turn_base=pc_hi.z + 10,
        x_ret_start=pc_hi.x + 4,
        bp=bp,
        pitch=ret_pitch,
        num_decks=ctx.return_decks,
    )
    ctx.register_sources(pc_ret, side="south")
    pc_ext_positions = tuple(pc_q_pins)
    ctx.cursor_x = pc_hi.x + 4 + 32 * ret_pitch + 6

    if not ctx.dual_sided:
        ctx.place_mux3_32(
            "npc_mux3",
            a_nets=[f"pc4_{b}" for b in range(32)],
            b_nets=[f"pcimm_{b}" for b in range(32)],
            c_nets=[None] + [f"alu_{b}" for b in range(1, 32)],
            sel0_net="npc_sel_0",
            sel1_net="npc_sel_1",
            out_prefix="next_pc",
        )

        pc4_inst, pc4_lo, pc4_hi = place_in_slot(
            m, ctx.adder32_unit, slot_x=ctx.cursor_x + col_clr, target_min_z=Z_MOD, rot_cw=1, name="pc4_add"
        )
        for b, p in enumerate(pc4_inst.bus_positions("a")):
            xd = bp.reserve_x(p.x)
            add_dest(f"pc_{b}", xd)
            drop_south_input(
                m,
                x_dst=xd,
                target=p,
                net=f"bp_pc_{b}",
                target_net="",
                early_z_offset=max(6, p.z - pc4_lo.z + 2),
                y_bp=y_bp,
            )
        b2_p = pc4_inst.bus_positions("b")[2]
        m.set_block((b2_p.x, 0, b2_p.z - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((b2_p.x, 1, b2_p.z - 1), Block.repeater(Direction.SOUTH, delay=1), net="pc4_const4")
        m.set_block((b2_p.x, 1, b2_p.z - 2), Block.redstone_block(), net="pc4_const4")
        allow_pin(m, "pc4_const4", b2_p)

        pc4_ret = route_stacked_return(
            m,
            pins=[(p, f"pc4_{b}", "") for b, p in enumerate(pc4_inst.bus_positions("sum"))],
            z_turn_base=pc4_hi.z + 6,
            x_ret_start=pc4_hi.x + 4,
            bp=bp,
            pitch=ret_pitch,
            num_decks=ctx.return_decks,
        )
        ctx.register_sources(pc4_ret, side="south")
        ctx.cursor_x = pc4_hi.x + 4 + 32 * ret_pitch + 6
    return pc_inst, pc_ext_positions
