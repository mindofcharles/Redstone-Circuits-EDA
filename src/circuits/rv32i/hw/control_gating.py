"""West-periphery scalar gating, branch conditions, and OR merges for RV32I control."""

from __future__ import annotations

from typing import Callable

from rsceda.hdl.module import Module, PlacedInstance, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def wire_rv32i_control_gating(
    m: Module,
    *,
    placed: dict[str, PlacedInstance],
    col_xs: dict[str, int],
    col_final_net: dict[str, str],
    build_west_spine: Callable[..., Vec3],
    z_g_stop: int,
    z_g_rst: int,
    z_g_ninst30: int,
    z_g_nzero: int,
    z_g_zero: int,
    z_g_nres0: int,
    z_g_res0: int,
    z_m_op0: int,
    z_m_op1: int,
    z_m_op3: int,
    z_m_npc0: int,
    z_m_halt: int,
    z_out_final: int,
) -> Module:
    """Wire scalar flag spines, branch/reset/halt gating, OR merges, and control ports."""
    # West external inputs:
    # 1. rst (splits to z_g_stop - 1 [OR'd with halted_in -> stop_wr_sp] AND z_g_rst - 1 [rst_sp])
    p_rst = Vec3(-6, 3, z_g_rst - 1)
    m.set_block((-6, 2, z_g_rst - 1), Block.glass())
    m.set_block((-6, 3, z_g_rst - 1), Block.repeater(Direction.EAST, delay=1), net="rst_in")
    # Route rst_in North along x = -5 from z_g_rst - 1 up to z_g_stop - 1 -> REPEATER(EAST) at (-4, 3, z_g_stop - 1) -> stop_wr_sp!
    for x in (-5, -4, -3, -2, -1):
        m.set_block((x, 2, z_g_rst - 1), Block.glass())
        m.set_block((x, 3, z_g_rst - 1), Block.dust(), net="rst_in")
    build_west_spine(
        zg=z_g_rst,
        target_keys=["op_rom_15", "mem_rom_3"],
        net="rst_sp",
        invert=False,
        start_x=0,
        feed_from_net="rst_in",
    )
    route_straight(
        m,
        (-5, 3, z_g_rst - 2),
        Direction.NORTH,
        (z_g_rst - 2) - (z_g_stop - 1),
        support=Block.glass(),
        repeater_interval=10,
        dust_since_refresh=1,
        net="rst_in",
    )
    m.set_block((-4, 2, z_g_stop - 1), Block.glass())
    m.set_block((-4, 3, z_g_stop - 1), Block.repeater(Direction.EAST, delay=1), net="rst_in")
    m.set_block((-3, 2, z_g_stop - 1), Block.glass())
    m.set_block((-3, 3, z_g_stop - 1), Block.dust(), net="stop_wr_or")
    m.allow_net_coupling("rst_in", "stop_wr_or")

    # 2. halted_in at (-10, 3, z_g_stop - 3): feeds stop_wr_or East AND drops to y=0 going South to pc_we!
    p_halted_in = Vec3(-10, 3, z_g_stop - 3)
    m.set_block((-10, 2, z_g_stop - 3), Block.glass())
    m.set_block((-10, 3, z_g_stop - 3), Block.repeater(Direction.EAST, delay=1), net="halted_in")
    for x in range(-9, -2):
        m.set_block((x, 2, z_g_stop - 3), Block.glass())
        m.set_block((x, 3, z_g_stop - 3), Block.dust(), net="halted_in")
    m.set_block((-3, 2, z_g_stop - 2), Block.glass())
    m.set_block((-3, 3, z_g_stop - 2), Block.repeater(Direction.SOUTH, delay=1), net="halted_in")
    m.allow_net_coupling("halted_in", "stop_wr_or")
    for x in (-2, -1):
        m.set_block((x, 2, z_g_stop - 1), Block.glass())
        m.set_block((x, 3, z_g_stop - 1), Block.dust(), net="stop_wr_or")
    build_west_spine(
        zg=z_g_stop,
        target_keys=["op_rom_0", "mem_rom_2", "bm_rom_0", "bm_rom_1", "bm_rom_2", "bm_rom_3"],
        net="stop_wr_sp",
        invert=False,
        start_x=0,
        feed_from_net="stop_wr_or",
    )

    # 3. inst30 (inverted -> ninst30_sp at z_g_ninst30)
    p_inst30 = build_west_spine(
        zg=z_g_ninst30,
        target_keys=["op_rom_13", "op_rom_14"],
        net="ninst30_sp",
        invert=True,
        start_x=0,
    )

    # 4. alu_zero (splits to z_g_nzero inverted and z_g_zero uninverted)
    p_alu_zero = Vec3(-2, 3, z_g_nzero - 1)
    m.set_block((-2, 2, z_g_nzero - 1), Block.glass())
    m.set_block((-2, 3, z_g_nzero - 1), Block.repeater(Direction.EAST, delay=1), net="alu_zero_in")
    for z in range(z_g_nzero - 1, z_g_zero):
        m.set_block((-1, 2, z), Block.glass())
        m.set_block((-1, 3, z), Block.dust(), net="alu_zero_in")
    build_west_spine(
        zg=z_g_nzero,
        target_keys=["f3_rom_7"],
        net="nalu_zero_sp",
        invert=True,
        start_x=0,
        feed_from_net="alu_zero_in",
    )
    build_west_spine(
        zg=z_g_zero,
        target_keys=["f3_rom_8"],
        net="alu_zero_sp",
        invert=False,
        start_x=0,
        feed_from_net="alu_zero_in",
    )

    # 5. alu_res0 (splits to z_g_nres0 inverted and z_g_res0 uninverted)
    p_alu_res0 = Vec3(-2, 3, z_g_nres0 - 1)
    m.set_block((-2, 2, z_g_nres0 - 1), Block.glass())
    m.set_block((-2, 3, z_g_nres0 - 1), Block.repeater(Direction.EAST, delay=1), net="alu_res0_in")
    for z in range(z_g_nres0 - 1, z_g_res0):
        m.set_block((-1, 2, z), Block.glass())
        m.set_block((-1, 3, z), Block.dust(), net="alu_res0_in")
    build_west_spine(
        zg=z_g_nres0,
        target_keys=["f3_rom_9"],
        net="nalu_res0_sp",
        invert=True,
        start_x=0,
        feed_from_net="alu_res0_in",
    )
    build_west_spine(
        zg=z_g_res0,
        target_keys=["f3_rom_10"],
        net="alu_res0_sp",
        invert=False,
        start_x=0,
        feed_from_net="alu_res0_in",
    )

    # Helper to merge one or more terminated columns into a destination column via an elevated y = 3
    # OR bar (so bars can safely cross any unrelated y = 0 Southbound columns in between!!).
    def merge_over_into(
        src_keys: list[str],
        dst_key: str,
        z_bar: int,
        bar_net: str,
    ) -> None:
        xd = col_xs[dst_key]
        dst_net = col_final_net[dst_key]
        src_xs = [col_xs[k] for k in src_keys]
        x_min = min(src_xs + [xd - 2])
        x_max = max(src_xs + [xd - 2])

        # Lift each src column from (xs, 0, z_bar - 1) via a short 1-block torch-free glass ramp?
        # Even cleaner: a 1x1 +4 torch tower? No, at z_bar - 1 we have space to climb 3 blocks South
        # OR simply tap a 1-way REPEATER(SOUTH) at y=0 into a 1x1 +4 tower (y=0..4) -> horizontal bar at y=4 ->
        # drop East from (xd - 3, 4, z_bar - 1) onto REPEATER(EAST) at (xd - 1, 0, z_bar)!!
        # WAIT: all bars run at y = 4 on DIFFERENT z_bar rows (spaced by 4), completely clear of y = 0 cols AND y = 3 spines!
        # Let's double-check: (xs, 0, z_bar - 1) = REPEATER(SOUTH) -> SOLID(xs, 0, z_bar) -> TORCH(1) -> SOLID(2) -> TORCH(3) -> SOLID(4)!
        # That's 1x1! ZERO horizontal footprint, non-inverting (+4), and lifts straight to y = 4!!
        tap_set = set(src_xs)
        for sk in src_keys:
            xs = col_xs[sk]
            snet = col_final_net[sk]
            # Replace dust at (xs, 0, z_bar - 1) with REPEATER(SOUTH) into 1x1 tower at (xs, 0..4, z_bar)
            m.set_block((xs, -1, z_bar - 1), Block.solid(), allow_shared_solid=True, allow_overwrite=True)
            m.set_block((xs, 0, z_bar - 1), Block.repeater(Direction.SOUTH, delay=1), net=snet, allow_overwrite=True)
            m.set_block((xs, 0, z_bar), Block.solid(), net=snet)
            m.set_block((xs, 1, z_bar), Block.torch(Direction.DOWN), net=snet)
            m.set_block((xs, 2, z_bar), Block.solid(), net=snet)
            m.set_block((xs, 3, z_bar), Block.torch(Direction.DOWN), net=snet)
            m.set_block((xs, 4, z_bar), Block.solid(), net=snet)
            # Tap South 1 block onto bar at z_bar + 1 with REPEATER(SOUTH) so multiple sources never backfeed each other!
            m.set_block((xs, 3, z_bar + 1), Block.glass())
            m.set_block((xs, 4, z_bar + 1), Block.repeater(Direction.SOUTH, delay=1), net=snet)
            m.allow_net_coupling(snet, bar_net)

        # Horizontal bar at y = 4, z = z_bar + 2 spanning [min(src_xs, xd - 3), max(src_xs, xd - 3)]!
        x_drop = xd - 3
        z_h = z_bar + 2
        b_min = min(src_xs + [x_drop])
        b_max = max(src_xs + [x_drop])
        # Drive from each source's (xs, 4, z_h) toward x_drop (note: if sources are both East and West of x_drop,
        # handle East wing going West and West wing going East!)
        east_s = [xs for xs in src_xs if xs >= x_drop]
        west_s = [xs for xs in src_xs if xs <= x_drop]
        if east_s:
            far_e = max(east_s)
            dist = 0
            for x in range(far_e, x_drop - 1, -1):
                if x == x_drop:
                    m.set_block((x, 3, z_h), Block.solid(), net=bar_net, allow_overwrite=True)
                    m.set_block((x, 4, z_h), Block.dust(), net=bar_net, allow_overwrite=True)
                elif x not in tap_set and dist >= 8 and x > x_drop:
                    m.set_block((x, 3, z_h), Block.glass())
                    m.set_block((x, 4, z_h), Block.repeater(Direction.WEST, delay=1), net=bar_net)
                    dist = 0
                else:
                    m.set_block((x, 3, z_h), Block.glass())
                    m.set_block((x, 4, z_h), Block.dust(), net=bar_net)
                    dist += 1
        if west_s:
            far_w = min(west_s)
            dist = 0
            for x in range(far_w, x_drop + 1):
                if x == x_drop:
                    m.set_block((x, 3, z_h), Block.solid(), net=bar_net, allow_overwrite=True)
                    m.set_block((x, 4, z_h), Block.dust(), net=bar_net, allow_overwrite=True)
                elif x not in tap_set and dist >= 8 and x < x_drop:
                    m.set_block((x, 3, z_h), Block.glass())
                    m.set_block((x, 4, z_h), Block.repeater(Direction.EAST, delay=1), net=bar_net)
                    dist = 0
                else:
                    m.set_block((x, 3, z_h), Block.glass())
                    m.set_block((x, 4, z_h), Block.dust(), net=bar_net)
                    dist += 1

        # Drop South 1 block from (x_drop, 4, z_h) -> (x_drop, 3, z_h + 1) -> East to (xd - 2, 1, z_h + 1) -> REPEATER(EAST) at (xd - 1, 0, z_h + 1)!
        #Wait: drop 4 blocks down from y=4 to y=0 along X takes 3 steps? Let's count!
        #   (xd - 4, 4, z_h) ->Wait: xd - 3 is 3 blocks West of xd!
        #   Let's check:
        #   (xd - 3, 4, z_h) on SOLID(3) -> step South to (xd - 3, 3, z_h + 1) on SOLID(2) ->
        #   step East to (xd - 2, 2, z_h + 1) on SOLID(1)? No, y=1 is 1 block too high for y=0 repeater!
        #   Fix: step South 2 blocks on x = xd - 3:
        #     (xd - 3, 4, z_h) on SOLID(3) -> (xd - 3, 3, z_h + 1) on SOLID(2) -> (xd - 3, 2, z_h + 2) on SOLID(1) ->
        #     step East to (xd - 2, 1, z_h + 2) on SOLID(xd - 2, 0, z_h + 2) -> REPEATER(EAST) at (xd - 1, 0, z_h + 2) -> dst col xd!
        #   CHECK THAT!! At z_h + 2, (xd - 1, 0, z_h + 2) is REPEATER(EAST) pointing directly into DUST(xd, 0, z_h + 2)!
        #   And (xd - 3) is 3 blocks West of xd (3 blocks East of col xd - 6)! ZERO crosstalk!
        m.set_block((x_drop, 2, z_h + 1), Block.solid(), net=bar_net)
        m.set_block((x_drop, 3, z_h + 1), Block.dust(), net=bar_net)
        m.set_block((x_drop, 1, z_h + 2), Block.solid(), net=bar_net)
        m.set_block((x_drop, 2, z_h + 2), Block.dust(), net=bar_net)
        m.set_block((xd - 2, -1, z_h + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((xd - 2, 0, z_h + 2), Block.solid(), net=bar_net)
        m.set_block((xd - 2, 1, z_h + 2), Block.dust(), net=bar_net)
        m.set_block((xd - 1, -1, z_h + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((xd - 1, 0, z_h + 2), Block.repeater(Direction.EAST, delay=1), net=bar_net)
        m.allow_net_coupling(bar_net, dst_net)
        # Ensure dst column at (xd, 0, z_h + 2) is DUST and refresh immediately at z_h + 3.
        m.set_block((xd, 0, z_h + 2), Block.dust(), net=dst_net, allow_overwrite=True)
        m.set_block(
            (xd, 0, z_h + 3),
            Block.repeater(Direction.SOUTH, delay=1),
            net=dst_net,
            allow_overwrite=True,
        )

    merge_over_into(["f3_rom_3"], "f3_rom_0", z_m_op0, "m_alu_op0")
    merge_over_into(["f3_rom_4"], "f3_rom_1", z_m_op1, "m_alu_op1")
    merge_over_into(["op_rom_13", "op_rom_14"], "f3_rom_5", z_m_op3, "m_alu_op3")
    merge_over_into(["mem_rom_3"], "op_rom_15", z_m_halt, "m_halt_set")
    merge_over_into(["f3_rom_7", "f3_rom_8", "f3_rom_9", "f3_rom_10"], "op_rom_10", z_m_npc0, "m_npc0")

    # Build pc_we = ~(halted_in | halt_set) cleanly at x = -9, y = 0 (3 blocks BELOW all y = 3 West inputs!)
    x_pcwe = -9
    # Drop halted_in South along x = -9 from y = 3 (z_g_stop - 3) down to y = 0 (z_g_stop + 1)
    m.set_block((x_pcwe, 2, z_g_stop - 3), Block.solid(), net="halted_in", allow_overwrite=True)
    m.set_block((x_pcwe, 1, z_g_stop - 2), Block.solid(), net="halted_in")
    m.set_block((x_pcwe, 2, z_g_stop - 2), Block.dust(), net="halted_in")
    m.set_block((x_pcwe, 0, z_g_stop - 1), Block.solid(), net="halted_in")
    m.set_block((x_pcwe, 1, z_g_stop - 1), Block.dust(), net="halted_in")
    m.set_block((x_pcwe, -1, z_g_stop), Block.solid(), allow_shared_solid=True)
    m.set_block((x_pcwe, 0, z_g_stop), Block.dust(), net="halted_in")
    m.set_block((x_pcwe, -1, z_g_stop + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((x_pcwe, 0, z_g_stop + 1), Block.repeater(Direction.SOUTH, delay=1), net="halted_in")

    xh = col_xs["op_rom_15"]
    hnet = col_final_net["op_rom_15"]
    z_htap = z_out_final - 5
    route_straight(
        m,
        (x_pcwe, 0, z_g_stop + 2),
        Direction.SOUTH,
        (z_htap + 1) - (z_g_stop + 2),
        repeater_interval=10,
        net="halted_in",
    )
    # Tap halt_set (op_rom_15) at z_htap West at y = 4 to x_pcwe + 5, then drop West to (x_pcwe + 1, 0, z_htap + 1)!
    m.set_block((xh, 0, z_htap), Block.dust(), net=hnet, allow_overwrite=True)
    m.set_block((xh - 1, -1, z_htap), Block.solid(), allow_shared_solid=True)
    m.set_block((xh - 1, 0, z_htap), Block.repeater(Direction.WEST, delay=1), net="htap_w")
    m.allow_net_coupling(hnet, "htap_w")
    m.set_block((xh - 2, 0, z_htap), Block.solid(), net="htap_w")
    m.set_block((xh - 2, 1, z_htap), Block.torch(Direction.DOWN), net="htap_w")
    m.set_block((xh - 2, 2, z_htap), Block.solid(), net="htap_w")
    m.set_block((xh - 2, 3, z_htap), Block.torch(Direction.DOWN), net="htap_w")
    m.set_block((xh - 2, 4, z_htap), Block.solid(), net="htap_w")
    m.set_block((xh - 3, 3, z_htap), Block.glass())
    m.set_block((xh - 3, 4, z_htap), Block.repeater(Direction.WEST, delay=1), net="htap_w")
    route_straight(
        m,
        (xh - 4, 4, z_htap),
        Direction.WEST,
        (xh - 4) - (x_pcwe + 7),
        support=Block.glass(),
        repeater_interval=10,
        net="htap_w",
    )
    # Boost at x_pcwe + 6, descend 4 blocks West: (+5,y=4)->(+4,y=3)->(+3,y=2)->(+2,y=1) on SOLID(+2,0)
    # (2 full blocks East of halted_in at x_pcwe -> ZERO coupling!), then REPEATER(SOUTH) -> OR bar!
    m.set_block((x_pcwe + 6, 3, z_htap), Block.glass())
    m.set_block((x_pcwe + 6, 4, z_htap), Block.repeater(Direction.WEST, delay=1), net="htap_w")
    for s in range(4):
        sx = x_pcwe + 5 - s
        sy = 4 - s
        m.set_block((sx, sy - 1, z_htap), Block.solid(), net="htap_w", allow_shared_solid=True)
        m.set_block((sx, sy, z_htap), Block.dust(), net="htap_w")
    m.set_block((x_pcwe + 2, -1, z_htap + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((x_pcwe + 2, 0, z_htap + 1), Block.repeater(Direction.SOUTH, delay=1), net="htap_w")
    m.set_block((x_pcwe + 2, -1, z_htap + 2), Block.solid(), allow_shared_solid=True)
    m.set_block((x_pcwe + 2, 0, z_htap + 2), Block.dust(), net="pc_stop_or")
    m.set_block((x_pcwe + 1, -1, z_htap + 2), Block.solid(), allow_shared_solid=True)
    m.set_block((x_pcwe + 1, 0, z_htap + 2), Block.dust(), net="pc_stop_or")
    m.set_block((x_pcwe, -1, z_htap + 2), Block.solid(), allow_shared_solid=True)
    m.set_block((x_pcwe, 0, z_htap + 2), Block.dust(), net="pc_stop_or")
    m.allow_net_coupling("halted_in", "pc_stop_or")
    m.allow_net_coupling("htap_w", "pc_stop_or")
    m.set_block((x_pcwe, -1, z_htap + 3), Block.solid(), allow_shared_solid=True)
    m.set_block((x_pcwe, 0, z_htap + 3), Block.target(), net="pc_stop_or")
    m.set_block((x_pcwe, -1, z_htap + 4), Block.solid(), allow_shared_solid=True)
    m.set_block((x_pcwe, 0, z_htap + 4), Block.torch(Direction.NORTH), net="pc_we_out")
    m.set_block((x_pcwe, -1, z_htap + 5), Block.solid(), allow_shared_solid=True)
    m.set_block((x_pcwe, 0, z_htap + 5), Block.dust(), net="pc_we_out")
    p_pc_we = Vec3(x_pcwe, 0, z_htap + 5)  # == z_out_final!

    # Expose inputs
    m.add_bus("opcode5", placed["op_rom"].bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)  # type: ignore[attr-defined]
    m.add_bus("funct3", placed["f3_rom"].bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)  # type: ignore[attr-defined]
    m.add_bus("addr_hi", placed["mem_rom"].bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)  # type: ignore[attr-defined]
    m.add_bus("bmask_key", placed["bm_rom"].bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)  # type: ignore[attr-defined]
    m.add_port("inst30", p_inst30, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("alu_zero", p_alu_zero, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("alu_res0", p_alu_res0, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("rst", p_rst, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("halted_in", p_halted_in, PortDirection.INPUT, signal_dir=Direction.EAST)

    def out_p(key: str) -> Vec3:
        return Vec3(col_xs[key], 0, z_out_final)

    m.add_port("rf_we", out_p("op_rom_0"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("pc_we", p_pc_we, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("halt_set", out_p("op_rom_15"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("io_we", out_p("mem_rom_2"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("rodata_sel", out_p("mem_rom_1"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("alu_b_sel", out_p("op_rom_3"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus(
        "bank_we",
        [out_p("bm_rom_0"), out_p("bm_rom_1"), out_p("bm_rom_2"), out_p("bm_rom_3")],
        PortDirection.OUTPUT,
        signal_dir=Direction.SOUTH,
    )
    m.add_bus("alu_a_sel", [out_p("op_rom_1"), out_p("op_rom_2")], PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("wb_sel", [out_p("op_rom_4"), out_p("op_rom_5")], PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus(
        "imm_fmt",
        [out_p("op_rom_6"), out_p("op_rom_7"), out_p("op_rom_8")],
        PortDirection.OUTPUT,
        signal_dir=Direction.SOUTH,
    )
    m.add_bus(
        "alu_op",
        [out_p("f3_rom_0"), out_p("f3_rom_1"), out_p("f3_rom_2"), out_p("f3_rom_5")],
        PortDirection.OUTPUT,
        signal_dir=Direction.SOUTH,
    )
    m.add_bus(
        "next_pc_sel",
        [out_p("op_rom_10"), out_p("op_rom_9")],
        PortDirection.OUTPUT,
        signal_dir=Direction.SOUTH,
    )
    return m
