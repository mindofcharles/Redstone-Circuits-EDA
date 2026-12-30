"""East SLT/SLTU comparators, wired-OR result collector, and zero-flag NOR for the spacious ALU."""

from __future__ import annotations

from circuits.lib.arithmetic.ops import _lift_torch_single
from circuits.lib.common.gates import build_not_gate, build_xor_gate
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def wire_spacious_slt_sltu(
    m: Module,
    *,
    adder_inst: PlacedInstance,
    width: int,
    slice_pitch: int,
    x_open: int,
    x_gate: int,
    t_neg_x: int,
    t_ovf_x: int,
    t_cout_x: int,
    Y_ADD: int,
    Y_SLT: int,
    Y_SLTU: int,
) -> None:
    """Wire SLT (negative XOR overflow) on ``Y_SLT`` and SLTU (NOT cout) on ``Y_SLTU``."""
    p_neg = adder_inst.port_pos("negative")  # (x_adder + 30, Y_ADD + 1, (W-1)*p + 3)
    p_ovf = adder_inst.port_pos("overflow")  # (x_adder + 33, Y_ADD + 1, W*p + 3)
    p_cout = adder_inst.port_pos("cout")     # (x_adder + 30, Y_ADD + 1, (W-1)*p + 1)

    slt_xor = m.place(build_xor_gate(), at=(x_open + 10, Y_SLT, 0), name="slt_xor")
    route_straight(
        m,
        (slt_xor.port_pos("out").x + 1, Y_SLT + 1, 1),
        Direction.EAST,
        (x_gate - 1) - (slt_xor.port_pos("out").x + 1),
        support=Block.glass(),
        net="res_slt_0",
    )
    m.allow_net_coupling("slt_xor.out", "res_slt_0")

    # Tap res_add_{W-1} South at (t_neg_x, Y_ADD + 1, p_neg.z) -> torch tower at z = p_neg.z + 2
    z_neg_tw = p_neg.z + 2
    m.set_block((t_neg_x, Y_ADD, p_neg.z + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((t_neg_x, Y_ADD + 1, p_neg.z + 1), Block.repeater(Direction.SOUTH, delay=1), net="slt_neg")
    m.set_block((t_neg_x, Y_ADD + 1, z_neg_tw), Block.solid(), net="slt_neg")
    m.allow_net_coupling(f"res_add_{width - 1}", "slt_neg")
    for ys in range(Y_ADD + 1, Y_SLT + 1, 2):
        m.set_block((t_neg_x, ys + 1, z_neg_tw), Block.torch(Direction.DOWN), net="slt_neg")
        m.set_block((t_neg_x, ys + 2, z_neg_tw), Block.solid(), net="slt_neg")
    m.set_block((t_neg_x, Y_SLT, z_neg_tw - 1), Block.glass())
    m.set_block((t_neg_x, Y_SLT + 1, z_neg_tw - 1), Block.repeater(Direction.NORTH, delay=1), net="slt_neg")
    rn1 = route_straight(
        m,
        (t_neg_x, Y_SLT + 1, z_neg_tw - 2),
        Direction.NORTH,
        (z_neg_tw - 2) - 0,
        support=Block.glass(),
        repeater_interval=10,
        net="slt_neg",
    )
    route_straight(
        m,
        (t_neg_x + 1, Y_SLT + 1, 0),
        Direction.EAST,
        (x_open + 9) - (t_neg_x + 1),
        support=Block.glass(),
        repeater_interval=10,
        dust_since_refresh=rn1.dust_since_refresh,
        net="slt_neg",
    )
    m.allow_net_coupling("slt_neg", "slt_xor.in_a")

    # Lift p_ovf at t_ovf_x -> North to z = 2 -> East straight into slt_xor.b
    top_ovf = _lift_torch_single(
        m,
        src_pos=p_ovf,
        src_net="adder.ovf_xor.out",
        tower_x=t_ovf_x,
        target_y=Y_SLT + 1,
        net="slt_ovf",
    )
    m.set_block((t_ovf_x, Y_SLT, top_ovf.z - 1), Block.glass())
    m.set_block((t_ovf_x, Y_SLT + 1, top_ovf.z - 1), Block.repeater(Direction.NORTH, delay=1), net="slt_ovf")
    ro1 = route_straight(
        m,
        (t_ovf_x, Y_SLT + 1, top_ovf.z - 2),
        Direction.NORTH,
        (top_ovf.z - 2) - 2,
        support=Block.glass(),
        repeater_interval=10,
        net="slt_ovf",
    )
    route_straight(
        m,
        (t_ovf_x + 1, Y_SLT + 1, 2),
        Direction.EAST,
        (x_open + 9) - (t_ovf_x + 1),
        support=Block.glass(),
        repeater_interval=10,
        dust_since_refresh=ro1.dust_since_refresh,
        net="slt_ovf",
    )
    m.allow_net_coupling("slt_ovf", "slt_xor.in_b")

    # SLTU = NOT(cout) on Floor Y_SLTU
    sltu_not = m.place(build_not_gate(), at=(x_open + 12, Y_SLTU, 1), name="sltu_not")
    route_straight(
        m,
        (sltu_not.port_pos("out").x + 1, Y_SLTU + 1, 1),
        Direction.EAST,
        (x_gate - 1) - (sltu_not.port_pos("out").x + 1),
        support=Block.glass(),
        net="res_sltu_0",
    )
    m.allow_net_coupling("sltu_not.out", "res_sltu_0")

    # Route p_cout East along z = (W-1)*p + 1 to x_open + 5, jog North 2 blocks into the
    # inter-slice air gap z_ct = (W-1)*p - 1, lift at t_cout_x to Y_SLTU + 1, then North to z=1!
    z_ct = (width - 1) * slice_pitch - 1
    m.set_block((p_cout.x + 1, Y_ADD, p_cout.z), Block.solid(), allow_shared_solid=True)
    m.set_block((p_cout.x + 1, Y_ADD + 1, p_cout.z), Block.repeater(Direction.EAST, delay=1), net="sltu_cout")
    m.allow_net_coupling("adder.cout_out", "sltu_cout")
    route_straight(
        m,
        (p_cout.x + 2, Y_ADD + 1, p_cout.z),
        Direction.EAST,
        (x_open + 5) - (p_cout.x + 2),
        repeater_interval=11,
        net="sltu_cout",
    )
    m.set_block((x_open + 5, Y_ADD, p_cout.z - 1), Block.solid(), allow_shared_solid=True)
    m.set_block((x_open + 5, Y_ADD + 1, p_cout.z - 1), Block.dust(), net="sltu_cout")
    m.set_block((x_open + 5, Y_ADD, z_ct), Block.solid(), allow_shared_solid=True)
    m.set_block((x_open + 5, Y_ADD + 1, z_ct), Block.dust(), net="sltu_cout")
    m.set_block((t_cout_x - 1, Y_ADD, z_ct), Block.solid(), allow_shared_solid=True)
    m.set_block((t_cout_x - 1, Y_ADD + 1, z_ct), Block.repeater(Direction.EAST, delay=1), net="sltu_cout")
    m.set_block((t_cout_x, Y_ADD + 1, z_ct), Block.solid(), net="sltu_cout")
    for ys in range(Y_ADD + 1, Y_SLTU + 1, 2):
        m.set_block((t_cout_x, ys + 1, z_ct), Block.torch(Direction.DOWN), net="sltu_cout")
        m.set_block((t_cout_x, ys + 2, z_ct), Block.solid(), net="sltu_cout")
    m.set_block((t_cout_x, Y_SLTU, z_ct - 1), Block.glass())
    m.set_block((t_cout_x, Y_SLTU + 1, z_ct - 1), Block.repeater(Direction.NORTH, delay=1), net="sltu_cout")
    rc1 = route_straight(
        m,
        (t_cout_x, Y_SLTU + 1, z_ct - 2),
        Direction.NORTH,
        (z_ct - 2) - 1,
        support=Block.glass(),
        repeater_interval=10,
        net="sltu_cout",
    )
    route_straight(
        m,
        (t_cout_x + 1, Y_SLTU + 1, 1),
        Direction.EAST,
        (x_open + 11) - (t_cout_x + 1),
        support=Block.glass(),
        repeater_interval=10,
        dust_since_refresh=rc1.dust_since_refresh,
        net="sltu_cout",
    )
    m.allow_net_coupling("sltu_cout", "sltu_not.in")


def wire_spacious_collector(
    m: Module,
    *,
    width: int,
    slice_pitch: int,
    compact_collector: bool,
    x_gate: int,
    Y_AND: int,
    Y_OR: int,
    Y_XOR: int,
    Y_ADD: int,
    Y_SLL_OUT: int,
    Y_SR_OUT: int,
    Y_SLT: int,
    Y_SLTU: int,
) -> tuple[list[Vec3], Vec3]:
    """Wire the East result collector shaft and zero-flag NOR gate."""
    # --- 5. East 8-Floor Downward Wired-OR Result Collector + ALU Zero Flag ---
    y_top_bit0 = max(Y_SR_OUT + 1, Y_SLTU + 1)
    y_top_other = Y_SR_OUT + 1
    result_positions: list[Vec3] = []

    if compact_collector:
        # Compact vertical switchback down-shaft: ONLY 10 blocks wide in X (x_gate .. x_gate + 10)!
        x_w = x_gate + 4
        x_e = x_gate + 8
        x_res_out = x_e + 2

        for i in range(width):
            z_out = i * slice_pitch + 1
            merge_net = f"alu_out_{i}"
            y_top_bit = y_top_bit0 if i == 0 else y_top_other

            for y_hi in range(y_top_bit, 0, -8):
                for d in range(5):
                    m.set_block(
                        (x_w + d, y_hi - d - 1, z_out),
                        Block.solid(),
                        net=merge_net,
                        allow_shared_solid=True,
                    )
                    m.set_block((x_w + d, y_hi - d, z_out), Block.dust(), net=merge_net)
                if y_hi > 5:
                    y_mid = y_hi - 4
                    m.set_block((x_e, y_mid - 1, z_out + 1), Block.solid(), allow_shared_solid=True)
                    m.set_block(
                        (x_e, y_mid, z_out + 1),
                        Block.repeater(Direction.SOUTH, delay=1),
                        net=merge_net,
                    )
                    m.set_block(
                        (x_e, y_mid - 1, z_out + 2),
                        Block.solid(),
                        net=merge_net,
                        allow_shared_solid=True,
                    )
                    m.set_block((x_e, y_mid, z_out + 2), Block.dust(), net=merge_net)
                    for d in range(1, 5):
                        m.set_block(
                            (x_e - d, y_mid - d - 1, z_out + 2),
                            Block.solid(),
                            net=merge_net,
                            allow_shared_solid=True,
                        )
                        m.set_block((x_e - d, y_mid - d, z_out + 2), Block.dust(), net=merge_net)
                    y_bot = y_hi - 8
                    m.set_block((x_w, y_bot - 1, z_out + 1), Block.solid(), allow_shared_solid=True)
                    m.set_block(
                        (x_w, y_bot, z_out + 1),
                        Block.repeater(Direction.NORTH, delay=1),
                        net=merge_net,
                    )

            m.set_block((x_res_out - 1, 0, z_out), Block.solid(), allow_shared_solid=True)
            m.set_block((x_res_out - 1, 1, z_out), Block.repeater(Direction.EAST, delay=1), net=merge_net)
            m.set_block((x_res_out, 0, z_out), Block.solid(), allow_shared_solid=True)
            m.set_block((x_res_out, 1, z_out), Block.dust(), net=merge_net)
            result_positions.append(Vec3(x_res_out, 1, z_out))

            active_floors = [
                ("and", Y_AND),
                ("or", Y_OR),
                ("xor", Y_XOR),
                ("add", Y_ADD),
                ("sll", Y_SLL_OUT),
                ("sr", Y_SR_OUT),
            ]
            if i == 0:
                active_floors.extend([("slt", Y_SLT), ("sltu", Y_SLTU)])

            for fname, y_fl in active_floors:
                y_act = y_fl + 1
                gate_net = f"alu_gate_{fname}_{i}"
                tap_net = f"alu_ftap_{fname}_{i}"
                supp = Block.solid() if y_act == 1 else Block.glass()

                m.set_block((x_gate + 1, y_fl, z_out), supp, allow_shared_solid=True)
                m.set_block((x_gate + 1, y_act, z_out), Block.repeater(Direction.EAST, delay=1), net=tap_net)
                m.set_block((x_gate + 2, y_fl, z_out), supp, allow_shared_solid=True)
                m.set_block((x_gate + 2, y_act, z_out), Block.dust(), net=tap_net)

                if y_act % 8 == 5:
                    # Plug straight East into shaft entry (x_w, y_act, z_out)
                    m.set_block((x_gate + 3, y_fl, z_out), supp, allow_shared_solid=True)
                    m.set_block(
                        (x_gate + 3, y_act, z_out),
                        Block.repeater(Direction.EAST, delay=1),
                        net=tap_net,
                    )
                else:
                    # y_act % 8 == 1 (AND=1, XOR=9): step North 1 block onto z_out - 1 -> run East to x_e -> plug South!
                    for x in range(x_gate + 2, x_e + 1):
                        m.set_block((x, y_fl, z_out - 1), supp, allow_shared_solid=True)
                        m.set_block((x, y_act, z_out - 1), Block.dust(), net=tap_net)

                m.allow_net_coupling(gate_net, tap_net)
                m.allow_net_coupling(tap_net, merge_net)
    else:
        # Wide straight 45-degree waterfall staircase for clear in-game visual inspection
        landing_ys = set(range(8, y_top_bit0, 10))
        stair_x_by_y: dict[int, int] = {}
        cx = x_gate + 6
        for y in range(y_top_bit0, 0, -1):
            stair_x_by_y[y] = cx
            cx += 3 if y in landing_ys else 1
        x_res_out = stair_x_by_y[1] + 2

        for i in range(width):
            z_out = i * slice_pitch + 1
            merge_net = f"alu_out_{i}"
            y_top_bit = y_top_bit0 if i == 0 else y_top_other

            for y in range(y_top_bit, 0, -1):
                sx = stair_x_by_y[y]
                if y in landing_ys and y < y_top_bit:
                    m.set_block((sx, y - 1, z_out), Block.solid(), net=merge_net, allow_shared_solid=True)
                    m.set_block((sx, y, z_out), Block.dust(), net=merge_net)
                    m.set_block((sx + 1, y - 1, z_out), Block.solid(), allow_shared_solid=True)
                    m.set_block((sx + 1, y, z_out), Block.repeater(Direction.EAST, delay=1), net=merge_net)
                    m.set_block((sx + 2, y - 1, z_out), Block.solid(), net=merge_net, allow_shared_solid=True)
                    m.set_block((sx + 2, y, z_out), Block.dust(), net=merge_net)
                else:
                    m.set_block((sx, y - 1, z_out), Block.solid(), net=merge_net, allow_shared_solid=True)
                    m.set_block((sx, y, z_out), Block.dust(), net=merge_net)

            m.set_block((x_res_out - 1, 0, z_out), Block.solid(), allow_shared_solid=True)
            m.set_block((x_res_out - 1, 1, z_out), Block.repeater(Direction.EAST, delay=1), net=merge_net)
            m.set_block((x_res_out, 0, z_out), Block.solid(), allow_shared_solid=True)
            m.set_block((x_res_out, 1, z_out), Block.dust(), net=merge_net)
            result_positions.append(Vec3(x_res_out, 1, z_out))

            active_floors = [
                ("and", Y_AND),
                ("or", Y_OR),
                ("xor", Y_XOR),
                ("add", Y_ADD),
                ("sll", Y_SLL_OUT),
                ("sr", Y_SR_OUT),
            ]
            if i == 0:
                active_floors.extend([("slt", Y_SLT), ("sltu", Y_SLTU)])

            for fname, y_fl in active_floors:
                y_act = y_fl + 1
                sx = stair_x_by_y[y_act]
                gate_net = f"alu_gate_{fname}_{i}"
                tap_net = f"alu_ftap_{fname}_{i}"

                m.set_block((x_gate + 1, y_fl, z_out), Block.glass())
                m.set_block((x_gate + 1, y_act, z_out), Block.repeater(Direction.EAST, delay=1), net=tap_net)
                m.set_block((x_gate + 2, y_fl, z_out), Block.glass())
                m.set_block((x_gate + 2, y_act, z_out), Block.dust(), net=tap_net)
                m.set_block((x_gate + 2, y_fl, z_out + 1), Block.glass())
                m.set_block((x_gate + 2, y_act, z_out + 1), Block.dust(), net=tap_net)
                m.set_block((x_gate + 2, y_fl, z_out + 2), Block.glass())
                m.set_block((x_gate + 2, y_act, z_out + 2), Block.dust(), net=tap_net)
                if sx > x_gate + 2:
                    route_straight(
                        m,
                        (x_gate + 3, y_act, z_out + 2),
                        Direction.EAST,
                        sx - (x_gate + 3),
                        support=Block.glass(),
                        repeater_interval=10,
                        dust_since_refresh=3,
                        net=tap_net,
                    )
                m.set_block((sx, y_fl, z_out + 1), Block.glass())
                m.set_block((sx, y_act, z_out + 1), Block.repeater(Direction.NORTH, delay=1), net=tap_net)
                m.allow_net_coupling(gate_net, tap_net)
                m.allow_net_coupling(tap_net, merge_net)

    # ALU Zero flag = NOR(result[0..W-1]) along x = x_res_out + 3, y = 4
    z_alu_zero_start = result_positions[0].z + 2
    z_alu_zero_end = result_positions[-1].z + 4
    alu_zero_taps: set[int] = set()
    for i, rp in enumerate(result_positions):
        zt = rp.z + 2
        alu_zero_taps.add(zt)
        z_net = f"aztap_{i}"
        m.set_block((x_res_out, 0, rp.z + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x_res_out, 1, rp.z + 1), Block.repeater(Direction.SOUTH, delay=1), net=z_net)
        m.set_block((x_res_out, 0, zt), Block.solid(), allow_shared_solid=True)
        m.set_block((x_res_out, 1, zt), Block.dust(), net=z_net)
        m.set_block((x_res_out + 1, 1, zt), Block.glass())
        m.set_block((x_res_out + 1, 2, zt), Block.dust(), net=z_net)
        m.set_block((x_res_out, 2, zt), Block.glass())
        m.set_block((x_res_out, 3, zt), Block.dust(), net=z_net)
        m.set_block((x_res_out + 1, 3, zt), Block.glass())
        m.set_block((x_res_out + 1, 4, zt), Block.dust(), net=z_net)
        m.set_block((x_res_out + 2, 3, zt), Block.glass())
        m.set_block((x_res_out + 2, 4, zt), Block.repeater(Direction.EAST, delay=1), net=z_net)
        m.allow_net_coupling(f"alu_out_{i}", z_net)
        m.allow_net_coupling(z_net, "alu_zero_or")

    dist = 0
    for z in range(z_alu_zero_start, z_alu_zero_end + 1):
        m.set_block((x_res_out + 3, 3, z), Block.glass())
        if z not in alu_zero_taps and dist >= 10 and z < z_alu_zero_end:
            m.set_block((x_res_out + 3, 4, z), Block.repeater(Direction.SOUTH, delay=1), net="alu_zero_or")
            dist = 0
        else:
            m.set_block((x_res_out + 3, 4, z), Block.dust(), net="alu_zero_or")
            dist += 1
    m.set_block((x_res_out + 3, 3, z_alu_zero_end + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((x_res_out + 3, 4, z_alu_zero_end + 1), Block.target(), net="alu_zero_or")
    m.set_block((x_res_out + 3, 3, z_alu_zero_end + 2), Block.solid(), allow_shared_solid=True)
    m.set_block((x_res_out + 3, 4, z_alu_zero_end + 2), Block.torch(Direction.NORTH), net="alu_flag_zero")
    m.set_block((x_res_out + 3, 3, z_alu_zero_end + 3), Block.solid(), allow_shared_solid=True)
    m.set_block((x_res_out + 3, 4, z_alu_zero_end + 3), Block.dust(), net="alu_flag_zero")
    return result_positions, Vec3(x_res_out + 3, 4, z_alu_zero_end + 3)
