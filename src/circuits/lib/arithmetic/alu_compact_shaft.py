"""East shifter output gating, 7-wide switchback collector shaft, and zero-flag NOR."""

from __future__ import annotations

from circuits.lib.arithmetic.ops import _build_vertical_torch_riser_clean
from rsceda.hdl.module import Module
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, BlockType, ComparatorMode, Direction, Vec3


def wire_compact_alu_outputs(
    m: Module,
    *,
    width: int,
    p: int,
    shamt_bits: int,
    use_fold: bool,
    x_core: int,
    x_shl_out: int,
    x_shr_out: int,
    y_shl_out: int,
    y_shr_out: int,
) -> tuple[list[Vec3], Vec3]:
    """Wire shifter output gates, vertical switchback collector shaft, and zero flag."""
    # 5. East Shifter Output Gates (n_en_sll & n_en_sr) + 7-Wide Switchback Down-Shaft
    x_spine = max(x_core + 52, max(x_shl_out, x_shr_out) + 5)
    x_gate = x_spine - 3
    x_shaft_l = x_spine + 1
    x_shaft_r = x_shaft_l + 6
    x_merge = x_shaft_l + 6  # SOLID(x_merge, 1, z0) merges core_out + shift_shaft!
    x_zero = x_merge + 2
    x_out = x_merge + 4

    # Lift n_en_sll (from op_dec at x_core + 47, y=8, z=-5) to (x_spine, y_shl_out + 2, -1)
    y_sll_sp = y_shl_out + 2
    y_sll_top = 8 + ((y_sll_sp - 8 + 3) // 4) * 4  # 16 for 4b, 28 for >=8b
    x_sll_pla = x_core + 47
    for z in (-4, -3, -2):
        m.set_block((x_sll_pla, 7, z), Block.glass())
        m.set_block((x_sll_pla, 8, z), Block.dust(), net="ctrl_n_en_sll")
    if x_spine - 2 >= x_sll_pla + 1:
        route_straight(
            m,
            (x_sll_pla + 1, 8, -2),
            Direction.EAST,
            (x_spine - 2) - (x_sll_pla + 1),
            support=Block.glass(),
            repeater_interval=10,
            net="ctrl_n_en_sll",
        )
    m.set_block((x_spine - 1, 7, -2), Block.glass())
    m.set_block((x_spine - 1, 8, -2), Block.repeater(Direction.EAST, delay=1), net="ctrl_n_en_sll")
    m.set_block((x_spine, 8, -2), Block.solid(), net="ctrl_n_en_sll")
    for ys in range(8, y_sll_top, 2):
        m.set_block((x_spine, ys + 1, -2), Block.torch(Direction.DOWN), net="ctrl_n_en_sll")
        m.set_block((x_spine, ys + 2, -2), Block.solid(), net="ctrl_n_en_sll")
    # Note: y_sll_top - y_sll_sp == 1 (16 -> 15 or 28 -> 27): SOLID(x_spine, y_sll_top, -2) ->
    # DUST(x_spine, y_sll_top, -1) -> wait: SOLID at y_sll_top powers REPEATER(SOUTH) at (x_spine, y_sll_top, -1),
    # or drop 1 step South? Better: DUST(x_spine, y_sll_top, -1) on SOLID(x_spine, y_sll_sp, -1)?
    # Even cleaner: tower up to y_sll_top (28) at z = -3? No, z=-2: SOLID(x_spine, y_sll_top, -2) strongly
    # powers DUST(x_spine, y_sll_top, -1) on SOLID(x_spine, y_sll_sp, -1), which weakly powers SOLID(x_spine, y_sll_sp, -1),
    # read by REPEATER(SOUTH) at (x_spine, y_sll_sp, 0)!!
    m.set_block((x_spine, y_sll_sp, -1), Block.solid(), net="ctrl_n_en_sll")
    m.set_block((x_spine, y_sll_top, -1), Block.dust(), net="ctrl_n_en_sll")
    m.allow_net_coupling("op_dec.out_n_en_sll", "ctrl_n_en_sll")

    # Lift n_en_sr (from op_dec at x_core + 50, y=8, z=-5) along z = -4 to (x_spine, y_sr_top, -4)
    y_sr_sp = y_shr_out + 2
    y_sr_top = 8 + ((y_sr_sp - 8 + 3) // 4) * 4  # 24 for 4b, 48 for >=8b
    x_sr_pla = x_core + 50
    m.set_block((x_sr_pla, 7, -4), Block.glass())
    m.set_block((x_sr_pla, 8, -4), Block.dust(), net="ctrl_n_en_sr")
    if x_spine - 2 >= x_sr_pla + 1:
        route_straight(
            m,
            (x_sr_pla + 1, 8, -4),
            Direction.EAST,
            (x_spine - 2) - (x_sr_pla + 1),
            support=Block.glass(),
            repeater_interval=10,
            net="ctrl_n_en_sr",
        )
    m.set_block((x_spine - 1, 7, -4), Block.glass())
    m.set_block((x_spine - 1, 8, -4), Block.repeater(Direction.EAST, delay=1), net="ctrl_n_en_sr")
    m.set_block((x_spine, 8, -4), Block.solid(), net="ctrl_n_en_sr")
    for ys in range(8, y_sr_top, 2):
        m.set_block((x_spine, ys + 1, -4), Block.torch(Direction.DOWN), net="ctrl_n_en_sr")
        m.set_block((x_spine, ys + 2, -4), Block.solid(), net="ctrl_n_en_sr")
    m.set_block((x_spine, y_sr_sp, -3), Block.solid(), net="ctrl_n_en_sr")
    m.set_block((x_spine, y_sr_top, -3), Block.dust(), net="ctrl_n_en_sr")
    m.set_block((x_spine, y_sr_sp - 1, -2), Block.glass())
    m.set_block((x_spine, y_sr_sp, -2), Block.repeater(Direction.SOUTH, delay=1), net="ctrl_n_en_sr")
    m.set_block((x_spine, y_sr_sp - 1, -1), Block.glass())
    m.set_block((x_spine, y_sr_sp, -1), Block.dust(), net="ctrl_n_en_sr")
    m.allow_net_coupling("op_dec.out_n_en_sr", "ctrl_n_en_sr")

    # Build the two overhead control spines along x = x_spine (y = y_sll_sp and y = y_sr_sp)
    z_gate_end = (width - 1) * p + 1
    gate_tap_zs = {i * p + 1 for i in range(width)}
    for y_sp, cnet in ((y_sll_sp, "ctrl_n_en_sll"), (y_sr_sp, "ctrl_n_en_sr")):
        m.set_block((x_spine, y_sp - 1, 0), Block.glass())
        m.set_block((x_spine, y_sp, 0), Block.repeater(Direction.SOUTH, delay=1), net=cnet)
        dist = 0
        for z in range(1, z_gate_end + 1):
            if z in gate_tap_zs:
                m.set_block((x_spine, y_sp - 1, z), Block.solid(), net=cnet)
                m.set_block((x_spine, y_sp, z), Block.dust(), net=cnet)
                dist += 1
            elif dist >= 9 and z < z_gate_end:
                m.set_block((x_spine, y_sp - 1, z), Block.glass())
                m.set_block((x_spine, y_sp, z), Block.repeater(Direction.SOUTH, delay=1), net=cnet)
                dist = 0
            else:
                m.set_block((x_spine, y_sp - 1, z), Block.glass())
                m.set_block((x_spine, y_sp, z), Block.dust(), net=cnet)
                dist += 1

    # Helper: 1 switchback loop dropping dy_e East (on z0) + dy_w West (on z0 + 1)
    def _place_switchback_loop(
        y_top: int, dy_e: int, dy_w: int, z0: int, net: str
    ) -> int:
        # Start at (x_shaft_l, y_top, z0) [must already exist or be placed as DUST]
        if m.get_block((x_shaft_l, y_top, z0)).kind is BlockType.AIR:
            m.set_block((x_shaft_l, y_top - 1, z0), Block.glass())
            m.set_block((x_shaft_l, y_top, z0), Block.dust(), net=net)
        m.set_block((x_shaft_l + 1, y_top - 1, z0), Block.glass())
        m.set_block((x_shaft_l + 1, y_top, z0), Block.repeater(Direction.EAST, delay=1), net=net)
        m.set_block((x_shaft_l + 2, y_top - 1, z0), Block.solid(), net=net)
        m.set_block((x_shaft_l + 2, y_top, z0), Block.dust(), net=net)
        cy = y_top
        for step in range(1, 5):
            sx = x_shaft_l + 2 + step  # x_shaft_l + 3 .. x_shaft_l + 6 (== x_shaft_r)
            if step > 4 - dy_e:
                cy -= 1
            m.set_block((sx, cy - 1, z0), Block.solid(), net=net)
            m.set_block((sx, cy, z0), Block.dust(), net=net)
        # Turn South onto z0 + 1 at x_shaft_r
        m.set_block((x_shaft_r, cy - 1, z0 + 1), Block.glass())
        m.set_block((x_shaft_r, cy, z0 + 1), Block.dust(), net=net)
        m.set_block((x_shaft_r - 1, cy - 1, z0 + 1), Block.glass())
        m.set_block((x_shaft_r - 1, cy, z0 + 1), Block.repeater(Direction.WEST, delay=1), net=net)
        m.set_block((x_shaft_r - 2, cy - 1, z0 + 1), Block.solid(), net=net)
        m.set_block((x_shaft_r - 2, cy, z0 + 1), Block.dust(), net=net)
        for step in range(1, 5):
            sx = x_shaft_r - 2 - step  # x_shaft_l + 3 .. x_shaft_l
            if step > 4 - dy_w:
                cy -= 1
            m.set_block((sx, cy - 1, z0 + 1), Block.solid(), net=net)
            m.set_block((sx, cy, z0 + 1), Block.dust(), net=net)
        # Turn North back onto (x_shaft_l, cy, z0)
        m.set_block((x_shaft_l, cy - 1, z0), Block.glass())
        m.set_block((x_shaft_l, cy, z0), Block.dust(), net=net)
        return cy

    # Per-bit gating, down-shaft, wired-OR merge with core.out[i], and zero-OR diode taps!
    result_positions: list[Vec3] = []
    for i in range(width):
        z0 = i * p
        sll_pre = f"sll_pre_{i}"
        sr_pre = f"sr_pre_{i}"
        sll_g = f"sll_g_{i}"
        sr_g = f"sr_g_{i}"
        shaft_net = f"sh_shaft_{i}"
        core_ext = f"core_ext_{i}"
        out_net = f"alu_out_{i}"

        # Gate shl.out[i] and shr.out[i] at x = x_gate (power-15 comparator side block!)
        for x_src_o, y_g, pre_net, g_net, cnet, src_sh_net in (
            (x_shl_out, y_shl_out, sll_pre, sll_g, "ctrl_n_en_sll", f"shl.sh{shamt_bits - 1}.mux.out_{i}"),
            (x_shr_out, y_shr_out, sr_pre, sr_g, "ctrl_n_en_sr", f"shr.sh{shamt_bits - 1}.mux.out_{i}"),
        ):
            if x_gate - 2 >= x_src_o + 1:
                route_straight(
                    m,
                    (x_src_o + 1, y_g, z0),
                    Direction.EAST,
                    (x_gate - 2) - (x_src_o + 1),
                    support=Block.glass(),
                    repeater_interval=10,
                    net=pre_net,
                )
            m.set_block((x_gate - 1, y_g - 1, z0), Block.glass())
            m.set_block((x_gate - 1, y_g, z0), Block.repeater(Direction.EAST, delay=1), net=pre_net)
            m.allow_net_coupling(src_sh_net, pre_net)

            m.set_block((x_gate, y_g - 1, z0), Block.glass())
            m.set_block(
                (x_gate, y_g, z0),
                Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
                net=g_net,
            )
            for x in (x_gate + 1, x_gate + 2, x_gate + 3):
                m.set_block((x, y_g - 1, z0), Block.glass())
                m.set_block((x, y_g, z0), Block.repeater(Direction.EAST, delay=1), net=g_net)

            # Power-15 side drop from (x_spine, y_g + 2, z0 + 1) -> (x_gate, y_g, z0 + 1)
            m.set_block((x_gate + 2, y_g - 1, z0 + 1), Block.glass())
            m.set_block((x_gate + 2, y_g, z0 + 1), Block.solid(), net=cnet)
            m.set_block((x_gate + 2, y_g + 1, z0 + 1), Block.dust(), net=cnet)
            m.set_block((x_gate + 1, y_g - 1, z0 + 1), Block.glass())
            m.set_block((x_gate + 1, y_g, z0 + 1), Block.repeater(Direction.WEST, delay=1), net=cnet)
            m.set_block((x_gate, y_g - 1, z0 + 1), Block.glass())
            m.set_block((x_gate, y_g, z0 + 1), Block.dust(), net=cnet)

            m.allow_net_coupling(pre_net, g_net)
            m.allow_net_coupling(cnet, g_net)
            m.allow_net_coupling(g_net, shaft_net)

        # Switchback down-shaft: y_shr_out -> y_shl_out (merges sll_g!) -> y = 5 -> ramp onto SOLID(x_merge, 1, z0)
        cy = y_shr_out
        if use_fold:
            # 45 -> 37 -> 29 -> 25 (merges sll_g at y=25!) -> 17 -> 9 -> 5
            for dy_e, dy_w in ((4, 4), (4, 4), (2, 2), (4, 4), (4, 4), (2, 2)):
                cy = _place_switchback_loop(cy, dy_e, dy_w, z0, shaft_net)
        else:
            # 21 -> 13 (merges sll_g at y=13!) -> 5
            for dy_e, dy_w in ((4, 4), (4, 4)):
                cy = _place_switchback_loop(cy, dy_e, dy_w, z0, shaft_net)
        assert cy == 5

        # Final East ramp from (x_shaft_l, 5, z0) down to (x_merge, 2, z0) on top of SOLID(x_merge, 1, z0)
        m.set_block((x_shaft_l + 1, 4, z0), Block.glass())
        m.set_block((x_shaft_l + 1, 5, z0), Block.repeater(Direction.EAST, delay=1), net=shaft_net)
        m.set_block((x_shaft_l + 2, 4, z0), Block.solid(), net=shaft_net)
        m.set_block((x_shaft_l + 2, 5, z0), Block.dust(), net=shaft_net)
        m.set_block((x_shaft_l + 3, 3, z0), Block.solid(), net=shaft_net)
        m.set_block((x_shaft_l + 3, 4, z0), Block.dust(), net=shaft_net)
        m.set_block((x_shaft_l + 4, 2, z0), Block.solid(), net=shaft_net)
        m.set_block((x_shaft_l + 4, 3, z0), Block.dust(), net=shaft_net)
        m.set_block((x_shaft_l + 5, 2, z0), Block.solid(), net=shaft_net)
        m.set_block((x_shaft_l + 5, 3, z0), Block.dust(), net=shaft_net)
        m.set_block((x_merge, 2, z0), Block.dust(), net=shaft_net)

        # Extend core.out[i] from (x_core + 46, 1, z0) straight East to REPEATER(EAST) at (x_merge - 1, 1, z0)
        x_core_out = x_core + 45
        if x_merge - 2 >= x_core_out + 1:
            route_straight(
                m,
                (x_core_out + 1, 1, z0),
                Direction.EAST,
                (x_merge - 2) - (x_core_out + 1),
                repeater_interval=10,
                net=core_ext,
            )
        m.set_block((x_merge - 1, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((x_merge - 1, 1, z0), Block.repeater(Direction.EAST, delay=1), net=core_ext)
        m.allow_net_coupling(f"core.core_out_{i}", core_ext)

        # Merge SOLID(x_merge, 1, z0) -> REPEATER(EAST) -> SOLID(x_zero, 1, z0) -> result[i] at (x_out, 1, z0)
        m.set_block((x_merge, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((x_merge, 1, z0), Block.solid(), net=out_net)
        m.set_block((x_merge + 1, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((x_merge + 1, 1, z0), Block.repeater(Direction.EAST, delay=1), net=out_net)
        m.set_block((x_zero, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((x_zero, 1, z0), Block.solid(), net=out_net)
        m.set_block((x_zero + 1, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((x_zero + 1, 1, z0), Block.repeater(Direction.EAST, delay=1), net=out_net)
        m.set_block((x_out, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((x_out, 1, z0), Block.dust(), net=out_net)

        # One-way upward glass diode tapping SOLID(x_zero, 1, z0) onto zero_or bus at (x_zero, 4, z0)
        m.set_block((x_zero, 2, z0), Block.dust(), net=out_net)
        m.set_block((x_zero + 1, 2, z0), Block.glass())
        m.set_block((x_zero + 1, 3, z0), Block.dust(), net=out_net)
        m.set_block((x_zero, 3, z0), Block.glass())
        m.set_block((x_zero, 4, z0), Block.dust(), net="zero_or")

        m.allow_net_coupling(core_ext, shaft_net)
        m.allow_net_coupling(core_ext, out_net)
        m.allow_net_coupling(shaft_net, out_net)
        m.allow_net_coupling(out_net, "zero_or")
        result_positions.append(Vec3(x_out, 1, z0))

    # 6. Zero Flag NOR Collector along x = x_zero, y = 4 -> flush South face at z = width * p + 6!
    z_zero_inv = width * p + 4
    z_zero_out = width * p + 6
    zero_tap_zs = {i * p for i in range(width)}
    dist = 0
    for z in range(1, z_zero_inv):
        if z in zero_tap_zs:
            dist += 1
            continue
        m.set_block((x_zero, 3, z), Block.glass())
        if z == z_zero_inv - 1 or (dist >= 9 and z < z_zero_inv - 1):
            m.set_block((x_zero, 4, z), Block.repeater(Direction.SOUTH, delay=1), net="zero_or")
            dist = 0
        else:
            m.set_block((x_zero, 4, z), Block.dust(), net="zero_or")
            dist += 1
    m.set_block((x_zero, 4, z_zero_inv), Block.solid(), net="zero_or")
    m.set_block((x_zero, 4, z_zero_inv + 1), Block.torch(Direction.NORTH), net="alu_flag_zero")
    m.set_block((x_zero, 3, z_zero_out), Block.glass())
    m.set_block((x_zero, 4, z_zero_out), Block.dust(), net="alu_flag_zero")
    m.allow_net_coupling("zero_or", "alu_flag_zero")
    return result_positions, Vec3(x_zero, 4, z_zero_out)
