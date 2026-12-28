"""Complete 32-bit RISC-V (RV32I) processor in 3D Minecraft Redstone."""

from __future__ import annotations

from circuits.lib.arithmetic import build_alu, build_ripple_carry_adder
from circuits.lib.layout import LayoutConfig, resolve_layout
from circuits.lib.memory import build_register, build_rom
from circuits.lib.mux import build_bus_mux2
from circuits.rv32i.hw.context import Rv32iBuildCtx, Rv32iLayoutInfo
from circuits.rv32i.hw.immgen import build_rv32i_immgen
from circuits.rv32i.hw.mem_ctrl_stage import build_rv32i_mem_and_ctrl
from circuits.rv32i.hw.pc_stage import build_rv32i_pc_cluster
from rsceda.hdl.backplane import BackplaneRouter
from rsceda.hdl.floorplan import (
    allow_pin,
    drop_and_turn_south_input,
    drop_side_input_along_x,
    drop_side_input_along_z,
    drop_south_input,
    place_in_slot,
    route_planar_l_return,
)
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def build_rv32i_cpu(
    text_words: list[int] | tuple[int, ...],
    *,
    rodata_words: list[int] | tuple[int, ...] = (),
    ram_words: int = 32,
    rom_words: int | None = None,
    layout: LayoutConfig | str | None = None,
) -> tuple[Module, Rv32iLayoutInfo]:
    """Build the complete 32-bit 3D Minecraft Redstone RV32I processor.

    Memory map (compatible with ``qemu-system-riscv32 -machine virt``):
    - ``0x80000000``: Instruction ROM (``.text``)
    - ``0x80008000``: Optional Read-Only Data ROM (``.rodata``)
    - ``0x80010000``: Byte-addressable Data RAM (4 x ``RAM(ram_words, 8)``)
    - ``0x10000000``: MMIO output register (``io_out``, combinational ``io_we``)
    - ``0x00100000``: MMIO finisher halt register (latches ``halted = 1``)

    External inputs:
    - ``clk`` (1-bit, ``signal_dir=NORTH``)
    - ``rst`` (1-bit, ``signal_dir=NORTH``)

    External outputs:
    - ``pc`` (32-bit bus, ``signal_dir=SOUTH``): current PC (resets to ``0x80000000``)
    - ``io_out`` (32-bit bus, ``signal_dir=SOUTH``): latched MMIO output word
    - ``io_we`` (1-bit, ``signal_dir=SOUTH``): asserted during a cycle that writes ``0x10000000``
    - ``halted`` (1-bit, ``signal_dir=SOUTH``): latched halt status
    """
    if not text_words:
        raise ValueError("text_words must contain at least one 32-bit instruction")
    if ram_words < 2 or (ram_words & (ram_words - 1)) != 0:
        raise ValueError("ram_words must be a power of two >= 2")

    eff_rom_words = 2
    while eff_rom_words < len(text_words):
        eff_rom_words <<= 1
    if rom_words is not None:
        if rom_words < len(text_words) or (rom_words & (rom_words - 1)) != 0:
            raise ValueError("rom_words must be a power of two >= len(text_words)")
        eff_rom_words = rom_words

    has_rodata = bool(rodata_words)
    eff_drom_words = 0
    padded_rodata: list[int] = []
    if has_rodata:
        eff_drom_words = 2
        while eff_drom_words < len(rodata_words):
            eff_drom_words <<= 1
        padded_rodata = [w & 0xFFFFFFFF for w in rodata_words] + [0] * (
            eff_drom_words - len(rodata_words)
        )

    padded_text = [w & 0xFFFFFFFF for w in text_words] + [0] * (eff_rom_words - len(text_words))
    rom_ab = eff_rom_words.bit_length() - 1
    ram_ab = ram_words.bit_length() - 1
    drom_ab = eff_drom_words.bit_length() - 1 if has_rodata else 0

    cfg = resolve_layout(layout)
    col_clr = cfg.backplane_col_clearance
    ret_pitch = cfg.backplane_return_pitch
    pair_bend = 1 if col_clr > 2 else 0

    m = Module(f"rv32i_rom{eff_rom_words}_ram{ram_words}")
    bp = BackplaneRouter(
        m,
        z_south_edge=0,
        y_base=0,
        col_clearance=col_clr,
        pack_tracks=True,
        track_floors=cfg.rv32i_backplane_floors,
    )
    y_bp = bp.y_dst

    Z_MOD = max(52, 2 * max(ram_ab, 5) + 42)

    sources: dict[str, int] = {}
    dests: dict[str, list[int]] = {}

    def add_dest(bp_name: str, x_dst: int) -> int:
        dests.setdefault(bp_name, []).append(x_dst)
        return x_dst

    # Reserve external clk (Track 0 exclusive!) and rst at far West.
    sources["clk"] = bp.reserve_x(0)
    sources["rst"] = bp.reserve_x(4)

    mux2_32 = build_bus_mux2(32, layout=cfg)
    reg32_unit = build_register(32, layout=cfg)
    adder32_unit = build_ripple_carry_adder(32, layout=cfg)
    ctx = Rv32iBuildCtx(
        m=m,
        bp=bp,
        cfg=cfg,
        z_mod=Z_MOD,
        y_bp=y_bp,
        col_clr=col_clr,
        ret_pitch=ret_pitch,
        pair_bend=pair_bend,
        mux2_32=mux2_32,
        reg32_unit=reg32_unit,
        adder32_unit=adder32_unit,
        sources=sources,
        dests=dests,
        cursor_x=12,
    )
    build_rv32i_mem_and_ctrl(
        ctx,
        ram_words=ram_words,
        ram_ab=ram_ab,
        has_rodata=has_rodata,
        padded_rodata=padded_rodata,
        drom_ab=drom_ab,
    )
    assert ctx.halt_inst is not None and ctx.halt_q is not None
    assert ctx.out_inst is not None and ctx.ctrl_inst is not None
    assert ctx.rf_inst is not None and ctx.io_we_ext_pos is not None
    halt_inst = ctx.halt_inst
    halt_q = ctx.halt_q
    out_inst = ctx.out_inst
    ctrl_inst = ctx.ctrl_inst
    rf_inst = ctx.rf_inst
    io_we_ext_pos = ctx.io_we_ext_pos

    # 9. Instruction ROM (eff_rom_words x 32, col_pitch=6) + 32-bit active-high-lock IR_latch
    irom_unit = build_rom(padded_text, width=32, col_pitch=6)
    irom_inst, irom_lo, irom_hi = place_in_slot(
        m, irom_unit, slot_x=ctx.cursor_x + col_clr + 4, target_min_z=Z_MOD, name="irom"
    )
    irom_outs = irom_inst.bus_positions("data")
    z_irom_out = irom_outs[0].z

    ir_drop_xs = {p.x - 3 for p in irom_outs}
    z_ir_clk_sp = z_irom_out + 1
    z_ir_lock = z_irom_out + 2

    x_ir_clk_dst = bp.reserve_x(irom_lo.x - col_clr)
    add_dest("clk", x_ir_clk_dst)
    x_ir_spine_start = irom_outs[0].x - 5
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

    ir_q_pins: list[tuple[Vec3, str, str]] = []
    for b, rp in enumerate(irom_outs):
        xb = rp.x
        pre_net = f"ir_pre_{b}"
        q_net = f"ir_q_{b}"
        m.set_block((xb, -1, z_irom_out + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xb, 0, z_irom_out + 1), Block.repeater(Direction.SOUTH, delay=1), net=pre_net)
        m.allow_net_coupling(f"irom.bit_{b}", pre_net)

        m.set_block((xb, -1, z_ir_lock), Block.solid(), allow_shared_solid=True)
        m.set_block((xb, 0, z_ir_lock), Block.repeater(Direction.SOUTH, delay=1), net=q_net)
        m.allow_net_coupling(pre_net, q_net)
        m.allow_net_coupling("ir_clk", q_net)

        m.set_block((xb, -1, z_irom_out + 3), Block.solid(), allow_shared_solid=True)
        m.set_block((xb, 0, z_irom_out + 3), Block.dust(), net=q_net)

        m.set_block((xb - 3, 1, z_ir_lock), Block.solid(), net="ir_clk")
        m.set_block((xb - 3, 2, z_ir_lock), Block.dust(), net="ir_clk")
        m.set_block((xb - 2, -1, z_ir_lock), Block.solid(), allow_shared_solid=True)
        m.set_block((xb - 2, 0, z_ir_lock), Block.solid(), net="ir_clk")
        m.set_block((xb - 2, 1, z_ir_lock), Block.dust(), net="ir_clk")
        m.set_block((xb - 1, -1, z_ir_lock), Block.solid(), allow_shared_solid=True)
        m.set_block((xb - 1, 0, z_ir_lock), Block.repeater(Direction.EAST, delay=1), net="ir_clk")

        if b >= 2:
            ir_q_pins.append((Vec3(xb, 0, z_irom_out + 3), f"inst_{b}", q_net))

    irom_ret = route_planar_l_return(
        m,
        pins=ir_q_pins,
        z_turn_base=z_irom_out + 6,
        x_ret_start=irom_hi.x + 4,
        bp=bp,
        pitch=ret_pitch,
    )
    sources.update(irom_ret)
    for b, p in enumerate(irom_inst.bus_positions("addr")):
        xd = bp.reserve_x(p.x)
        add_dest(f"pc_{b + 2}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_pc_{b + 2}", target_net="", y_bp=y_bp)
    ctx.cursor_x = irom_hi.x + 4 + 30 * ret_pitch + 6

    # 10. Immediate Generator (rot_cw=1: inst[7..31] -> imm[0..31])
    ig_inst, ig_lo, ig_hi = place_in_slot(
        m, build_rv32i_immgen(), slot_x=ctx.cursor_x + col_clr, target_min_z=Z_MOD, rot_cw=1, name="immgen"
    )
    for b, p in enumerate(ig_inst.bus_positions("inst_hi")):
        xd = bp.reserve_x(p.x)
        add_dest(f"inst_{7 + b}", xd)
        drop_south_input(m, x_dst=xd, target=p, net=f"bp_inst_{7 + b}", target_net="", y_bp=y_bp)
    for b, p in enumerate(ig_inst.bus_positions("imm_fmt")):
        xd = bp.reserve_x(ig_hi.x + col_clr + col_clr * b)
        add_dest(f"imm_fmt_{b}", xd)
        drop_side_input_along_z(
            m, x_dst=xd, target=p, sdir=Direction.WEST, net=f"bp_imm_fmt_{b}", target_net="", y_bp=y_bp
        )
    ig_x_ret = ig_hi.x + col_clr + 3 * col_clr + 2
    ig_ret = route_planar_l_return(
        m,
        pins=[(p, f"imm_{b}", "") for b, p in enumerate(ig_inst.bus_positions("imm"))],
        z_turn_base=ig_hi.z + 6,
        x_ret_start=ig_x_ret,
        bp=bp,
        pitch=ret_pitch,
    )
    sources.update(ig_ret)
    ctx.cursor_x = ig_x_ret + 32 * ret_pitch + 6

    # 11. ALUB Mux (0=rd2, 1=imm), 32-bit ALU, ALUA Mux (0=rd1, 1=pc, 2=0)
    ctx.place_mux2_32(
        "alub_mux",
        a_nets=[f"rd2_{b}" for b in range(32)],
        b_nets=[f"imm_{b}" for b in range(32)],
        sel_net="alu_b_sel",
        out_prefix="alu_b",
    )

    alu_west_margin = 12
    alu_inst, alu_lo, alu_hi = place_in_slot(
        m,
        build_alu(32, layout=cfg),
        slot_x=ctx.cursor_x + alu_west_margin,
        target_min_z=Z_MOD,
        rot_cw=1,
        name="alu",
    )
    for b, (pa, pb) in enumerate(zip(alu_inst.bus_positions("a"), alu_inst.bus_positions("b"))):
        xda = bp.reserve_x(pa.x + pair_bend)
        xdb = bp.reserve_x(pb.x - pair_bend)
        add_dest(f"alu_a_{b}", xda)
        add_dest(f"alu_b_{b}", xdb)
        drop_south_input(
            m,
            x_dst=xda,
            target=pa,
            net=f"bp_alu_a_{b}",
            target_net="",
            early_z_offset=max(0, pa.z - alu_lo.z + 2),
            y_bp=y_bp,
        )
        drop_south_input(
            m,
            x_dst=xdb,
            target=pb,
            net=f"bp_alu_b_{b}",
            target_net="",
            early_z_offset=max(0, pb.z - alu_lo.z + 2),
            y_bp=y_bp,
        )
    for b, p in enumerate(alu_inst.bus_positions("op")):
        xd = bp.reserve_x(alu_hi.x + col_clr + col_clr * b)
        add_dest(f"alu_op_{b}", xd)
        drop_side_input_along_z(
            m, x_dst=xd, target=p, sdir=Direction.WEST, net=f"bp_alu_op_{b}", target_net="", y_bp=y_bp
        )

    p_az = alu_inst.port_pos("zero")
    x_az_ret = bp.reserve_x(min(alu_lo.x - 4, p_az.x - 8))
    az_net = "bp_alu_zero"
    allow_pin(m, az_net, p_az)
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
        m, (x_az_ret, 0, p_az.z - 2), Direction.NORTH, (p_az.z - 2) - 1, repeater_interval=10, net=az_net
    )
    sources["alu_zero"] = x_az_ret

    alu_res_x_start = alu_hi.x + col_clr + 4 * col_clr + 2
    alu_res_ret = route_planar_l_return(
        m,
        pins=[(p, f"alu_{b}", "") for b, p in enumerate(alu_inst.bus_positions("result"))],
        z_turn_base=alu_hi.z + 6,
        x_ret_start=alu_res_x_start,
        bp=bp,
        pitch=ret_pitch,
    )
    sources.update(alu_res_ret)
    ctx.cursor_x = alu_res_x_start + 32 * ret_pitch + 6

    ctx.place_mux2_32(
        "alua_m01",
        a_nets=[f"rd1_{b}" for b in range(32)],
        b_nets=[f"pc_{b}" for b in range(32)],
        sel_net="alu_a_sel_0",
        out_prefix="alua01",
    )
    ctx.place_mux2_32(
        "alua_top",
        a_nets=[f"alua01_{b}" for b in range(32)],
        b_nets=[None] * 32,
        sel_net="alu_a_sel_1",
        out_prefix="alu_a",
    )

    # 12. PC Cluster: PC+imm, PC Register (0x80000000 reset), NextPC Mux, PC+4
    pc_inst, pc_ext_positions = build_rv32i_pc_cluster(ctx)

    # =========================================================================
    # 13. Route ALL Backplane nets using Left-Edge Interval Packing!
    # =========================================================================
    pack_specs: list[tuple[str, int, list[int], str, list[str] | None, bool]] = []
    for bp_name, src_x in sources.items():
        dlist = dests.get(bp_name)
        if not dlist:
            continue
        is_excl = bp_name == "clk"  # clk stays on Track 0 for fastest IR_latch locking!
        pack_specs.append((bp_name, src_x, dlist, "south", None, is_excl))
    bp.route_packed(pack_specs)

    # Expose top-level external ports
    m.add_port("clk", Vec3(sources["clk"], 0, 0), PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_port("rst", Vec3(sources["rst"], 0, 0), PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_bus("pc", pc_ext_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("io_out", out_inst.bus_positions("q"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("io_we", io_we_ext_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("halted", halt_q, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)

    info = Rv32iLayoutInfo(
        rom_words=eff_rom_words,
        drom_words=eff_drom_words,
        ram_words=ram_words,
        has_rodata=has_rodata,
        num_backplane_tracks=bp.num_tracks,
        pc_inst=pc_inst,
        irom_inst=irom_inst,
        ctrl_inst=ctrl_inst,
        rf_inst=rf_inst,
        alu_inst=alu_inst,
        out_inst=out_inst,
        halt_inst=halt_inst,
    )
    return m, info
