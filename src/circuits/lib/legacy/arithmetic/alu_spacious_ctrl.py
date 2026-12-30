"""North-periphery opcode decoder and control distribution for the spacious multi-floor ALU."""

from __future__ import annotations

from circuits.lib.arithmetic.ops import _build_torch_riser, _lift_torch_single
from circuits.lib.legacy.mux import build_decoder
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def wire_spacious_control(
    m: Module,
    *,
    width: int,
    slice_pitch: int,
    compact_collector: bool,
    x_gate: int,
    x_adder: int,
    shr_inst: PlacedInstance,
    Y_AND: int,
    Y_OR: int,
    Y_XOR: int,
    Y_ADD: int,
    Y_SLL_OUT: int,
    Y_SR: int,
    Y_SR_OUT: int,
    Y_SLT: int,
    Y_SLTU: int,
) -> tuple[PlacedInstance, Vec3]:
    """Place and wire the opcode decoder, sub/arith controls, and comparator output gates."""
    # --- 4. Opcode Decoder & Control Distribution on North Periphery ---
    z_op_base = -32 if compact_collector else -44
    x_op_base = x_gate - 26
    op_dec = m.place(build_decoder(3, row_pitch=3), at=(x_op_base, 0, z_op_base), name="op_dec")
    dec_outs = op_dec.bus_positions("out")  # 8 pins at x = x_op_base + 20 = x_gate - 6, y = 0

    op3_pos = Vec3(x_op_base + 18, 2, z_op_base)
    m.set_block((op3_pos.x, 1, op3_pos.z), Block.solid(), allow_shared_solid=True)
    m.set_block(op3_pos, Block.repeater(Direction.SOUTH, delay=1), net="op3_sig")
    m.set_block((op3_pos.x, 1, op3_pos.z + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((op3_pos.x, 2, op3_pos.z + 1), Block.dust(), net="op3_sig")
    route_straight(
        m,
        (op3_pos.x + 1, 2, op3_pos.z + 1),
        Direction.EAST,
        2,
        support=Block.solid(),
        net="op3_sig",
    )
    x_op3_in = op3_pos.x + 4
    op3_taps = _build_torch_riser(
        m,
        x_in=x_op3_in,
        y_start=2,
        z=op3_pos.z + 1,
        target_ys=[2, Y_SR + 2],
        x_out=x_op3_in + 5,
        net="op3_sig",
    )

    # 4a. Route op[3] (from op3_taps[Y_SR + 2]) to shr.arith (y = Y_SR + 1)
    p_arith = shr_inst.port_pos("arith")
    op3_sh = op3_taps[Y_SR + 2]
    m.set_block((op3_sh.x, Y_SR + 1, op3_sh.z - 1), Block.glass())
    m.set_block((op3_sh.x, Y_SR + 2, op3_sh.z - 1), Block.repeater(Direction.NORTH, delay=1), net="op3_arith")
    m.allow_net_coupling("op3_sig", "op3_arith")
    route_straight(
        m,
        (op3_sh.x, Y_SR + 2, op3_sh.z - 2),
        Direction.NORTH,
        2,
        support=Block.glass(),
        net="op3_arith",
    )
    z_arith_n = op3_sh.z - 4
    r_ar_w = route_straight(
        m,
        (op3_sh.x - 1, Y_SR + 2, z_arith_n),
        Direction.WEST,
        (op3_sh.x - 1) - (-4),
        support=Block.glass(),
        repeater_interval=10,
        dust_since_refresh=2,
        net="op3_arith",
    )
    r_ar_s = route_straight(
        m,
        (-4, Y_SR + 2, z_arith_n + 1),
        Direction.SOUTH,
        p_arith.z - (z_arith_n + 1),
        support=Block.glass(),
        repeater_interval=10,
        dust_since_refresh=r_ar_w.dust_since_refresh,
        net="op3_arith",
    )
    if r_ar_s.dust_since_refresh > 8:
        m.set_block(
            (-4, Y_SR + 2, p_arith.z - 1),
            Block.repeater(Direction.SOUTH, delay=1),
            net="op3_arith",
            allow_overwrite=True,
        )
        drop_dist = 1
    else:
        drop_dist = r_ar_s.dust_since_refresh
    m.set_block((-4, Y_SR + 1, p_arith.z), Block.solid(), net="op3_arith", allow_overwrite=True)
    m.set_block((-3, Y_SR, p_arith.z), Block.solid(), allow_shared_solid=True)
    m.set_block((-3, Y_SR + 1, p_arith.z), Block.dust(), net="op3_arith")
    route_straight(
        m,
        (-2, Y_SR + 1, p_arith.z),
        Direction.EAST,
        (p_arith.x - 1) - (-2),
        support=Block.glass(),
        repeater_interval=10,
        dust_since_refresh=drop_dist + 1,
        net="op3_arith",
    )
    m.allow_net_coupling("op3_arith", "shr.fill_and.in_b")

    # 4b. Build is_sub = op[3] OR dec[2] (SLT) OR dec[3] (SLTU) at y = 0, x = x_gate + 6,
    #     lift to y = Y_ADD + 8 = 20, route West along z_dec3 + 2 to x = 4, drop to y = Y_ADD + 4 = 16.
    x_sub_bar = x_gate + 6
    z_dec2 = dec_outs[2].z
    z_dec3 = dec_outs[3].z
    op3_low = op3_taps[2]
    z_sub_op3 = z_dec2 - 2
    m.set_block((op3_low.x + 1, 1, op3_low.z), Block.solid(), net="sub_src_op3")
    m.set_block((op3_low.x + 1, 2, op3_low.z), Block.dust(), net="sub_src_op3")
    m.set_block((op3_low.x + 2, 0, op3_low.z), Block.solid(), net="sub_src_op3")
    m.set_block((op3_low.x + 2, 1, op3_low.z), Block.dust(), net="sub_src_op3")
    m.set_block((op3_low.x + 3, -1, op3_low.z), Block.solid(), allow_shared_solid=True)
    m.set_block((op3_low.x + 3, 0, op3_low.z), Block.dust(), net="sub_src_op3")
    m.allow_net_coupling("op3_sig", "sub_src_op3")
    route_straight(
        m,
        (op3_low.x + 3, 0, op3_low.z + 1),
        Direction.SOUTH,
        z_sub_op3 - (op3_low.z + 1),
        repeater_interval=10,
        dust_since_refresh=3,
        net="sub_src_op3",
    )
    m.set_block((x_gate + 5, -1, z_sub_op3), Block.solid(), allow_shared_solid=True)
    m.set_block((x_gate + 5, 0, z_sub_op3), Block.repeater(Direction.EAST, delay=1), net="sub_src_op3")
    m.allow_net_coupling("sub_src_op3", "is_sub")

    for z in range(z_sub_op3, z_dec3 + 1):
        m.set_block((x_sub_bar, -1, z), Block.solid(), allow_shared_solid=True)
        m.set_block((x_sub_bar, 0, z), Block.dust(), net="is_sub")

    sub_top = _lift_torch_single(
        m,
        src_pos=Vec3(x_sub_bar, 0, z_dec3),
        src_net="is_sub",
        tower_x=x_sub_bar + 2,
        target_y=Y_ADD + 8,
        net="is_sub",
    )
    z_sub_w = z_dec3 + 1
    m.set_block((sub_top.x, Y_ADD + 7, z_sub_w), Block.glass())
    m.set_block((sub_top.x, Y_ADD + 8, z_sub_w), Block.repeater(Direction.SOUTH, delay=1), net="is_sub")
    m.set_block((sub_top.x, Y_ADD + 7, z_sub_w + 1), Block.glass())
    m.set_block((sub_top.x, Y_ADD + 8, z_sub_w + 1), Block.dust(), net="is_sub")
    z_sub_lane = z_sub_w + 1
    r_sub_w = route_straight(
        m,
        (sub_top.x - 1, Y_ADD + 8, z_sub_lane),
        Direction.WEST,
        (sub_top.x - 1) - 4,
        support=Block.glass(),
        repeater_interval=10,
        dust_since_refresh=1,
        net="is_sub",
    )
    if r_sub_w.dust_since_refresh > 8:
        m.set_block(
            (5, Y_ADD + 8, z_sub_lane),
            Block.repeater(Direction.WEST, delay=1),
            net="is_sub",
            allow_overwrite=True,
        )
    m.set_block((4, Y_ADD + 7, z_sub_lane), Block.solid(), net="is_sub", allow_overwrite=True)
    for step in range(1, 5):
        sz = z_sub_lane + step
        sy = (Y_ADD + 8) - step
        m.set_block((4, sy - 1, sz), Block.solid(), net="is_sub", allow_shared_solid=True)
        m.set_block((4, sy, sz), Block.dust(), net="is_sub")

    z_sub_end = (width - 1) * slice_pitch + 4
    sub_tap_zs = {-2} | {i * slice_pitch + 4 for i in range(width)}
    dist = 5
    for z in range(z_sub_lane + 5, z_sub_end + 1):
        m.set_block((4, Y_ADD + 3, z), Block.glass())
        if z not in sub_tap_zs and dist >= 9 and z < z_sub_end:
            m.set_block((4, Y_ADD + 4, z), Block.repeater(Direction.SOUTH, delay=1), net="is_sub")
            dist = 0
        else:
            m.set_block((4, Y_ADD + 4, z), Block.dust(), net="is_sub")
            dist += 1

    # Drop is_sub East at every bit i (z_b2 = i*p + 4) into binv_{i}.b (8, Y_ADD + 1, z_b2)
    for i in range(width):
        z_b2 = i * slice_pitch + 4
        m.set_block((4, Y_ADD + 3, z_b2), Block.solid(), net="is_sub", allow_overwrite=True)
        for step in range(1, 4):
            sx = 4 + step
            sy = (Y_ADD + 4) - step
            m.set_block((sx, sy - 1, z_b2), Block.solid(), net="is_sub", allow_shared_solid=True)
            m.set_block((sx, sy, z_b2), Block.dust(), net="is_sub")
        m.allow_net_coupling("is_sub", f"binv_{i}.in_b")

    # Tap is_sub East at z=-2, y=Y_ADD+4 to x_adder - 3 (15), South to z=4, descend East to adder.fa0.cin (21, 13, 4)
    x_cin_drop = x_adder - 3
    m.set_block((5, Y_ADD + 3, -2), Block.glass())
    m.set_block((5, Y_ADD + 4, -2), Block.repeater(Direction.EAST, delay=1), net="sub_cin")
    m.allow_net_coupling("is_sub", "sub_cin")
    route_straight(
        m,
        (6, Y_ADD + 4, -2),
        Direction.EAST,
        x_cin_drop - 6,
        support=Block.glass(),
        repeater_interval=10,
        net="sub_cin",
    )
    m.set_block((x_cin_drop, Y_ADD + 3, -1), Block.glass())
    m.set_block((x_cin_drop, Y_ADD + 4, -1), Block.repeater(Direction.SOUTH, delay=1), net="sub_cin")
    route_straight(
        m,
        (x_cin_drop, Y_ADD + 4, 0),
        Direction.SOUTH,
        4,
        support=Block.glass(),
        net="sub_cin",
    )
    m.set_block((x_cin_drop, Y_ADD + 3, 4), Block.solid(), net="sub_cin", allow_overwrite=True)
    for step in range(1, 4):
        sx = x_cin_drop + step
        sy = (Y_ADD + 4) - step
        m.set_block((sx, sy - 1, 4), Block.solid(), net="sub_cin", allow_shared_solid=True)
        m.set_block((sx, sy, 4), Block.dust(), net="sub_cin")
    for sx in (x_cin_drop + 4, x_cin_drop + 5):
        m.set_block((sx, Y_ADD, 4), Block.solid(), allow_shared_solid=True)
        m.set_block((sx, Y_ADD + 1, 4), Block.dust(), net="sub_cin")
    m.allow_net_coupling("sub_cin", "adder.fa0.cin")

    # 4c. Build all 8 inverted floor-disable ~en torch towers at x_tw = x_gate - 3
    #     and South spines at x = x_gate - 1 feeding comparator NORTH sides!
    floor_primary_dec: list[tuple[str, int, int, int]] = [
        ("and", Y_AND, 7, width),
        ("or", Y_OR, 6, width),
        ("xor", Y_XOR, 4, width),
        ("add", Y_ADD, 0, width),
        ("sll", Y_SLL_OUT, 1, width),
        ("sr", Y_SR_OUT, 5, width),
        ("slt", Y_SLT, 2, 1),
        ("sltu", Y_SLTU, 3, 1),
    ]

    for fname, y_fl, dec_idx, nbits in floor_primary_dec:
        z_r = dec_outs[dec_idx].z
        nen_net = f"nen_{fname}"
        x_tw = x_gate - 3

        m.set_block((x_gate - 5, -1, z_r), Block.solid(), allow_shared_solid=True)
        m.set_block((x_gate - 5, 0, z_r), Block.dust(), net=nen_net)
        m.set_block((x_gate - 4, -1, z_r), Block.solid(), allow_shared_solid=True)
        m.set_block((x_gate - 4, 0, z_r), Block.repeater(Direction.EAST, delay=1), net=nen_net)
        m.set_block((x_tw, -1, z_r), Block.solid(), allow_shared_solid=True)
        m.set_block((x_tw, 0, z_r), Block.solid(), net=nen_net)
        m.allow_net_coupling(f"op_dec.out_{dec_idx}", nen_net)

        if dec_idx in (2, 3):
            tap_net = f"sub_src_d{dec_idx}"
            m.set_block((x_tw + 1, -1, z_r), Block.solid(), allow_shared_solid=True)
            m.set_block((x_tw + 1, 0, z_r), Block.repeater(Direction.EAST, delay=1), net=tap_net)
            route_straight(
                m,
                (x_tw + 2, 0, z_r),
                Direction.EAST,
                (x_sub_bar - 2) - (x_tw + 2),
                net=tap_net,
            )
            m.set_block((x_sub_bar - 1, -1, z_r), Block.solid(), allow_shared_solid=True)
            m.set_block((x_sub_bar - 1, 0, z_r), Block.repeater(Direction.EAST, delay=1), net=tap_net)
            m.allow_net_coupling(nen_net, tap_net)
            m.allow_net_coupling(tap_net, "is_sub")

        y_inv = y_fl + 2
        for ys in range(0, y_inv, 2):
            m.set_block((x_tw, ys + 1, z_r), Block.torch(Direction.DOWN), net=nen_net)
            m.set_block((x_tw, ys + 2, z_r), Block.solid(), net=nen_net)

        m.set_block((x_gate - 2, y_inv - 1, z_r), Block.glass())
        m.set_block((x_gate - 2, y_inv, z_r), Block.repeater(Direction.EAST, delay=1), net=nen_net)
        m.set_block((x_gate - 1, y_inv - 1, z_r), Block.glass())
        m.set_block((x_gate - 1, y_inv, z_r), Block.dust(), net=nen_net)
        m.set_block((x_gate - 1, y_inv, z_r + 1), Block.glass())
        m.set_block((x_gate - 1, y_inv + 1, z_r + 1), Block.dust(), net=nen_net)

        y_sp = y_fl + 3
        z_last_drop = (nbits - 1) * slice_pitch - 1  # z_drop = z_out - 2 = i*p - 1
        spine_tap_zs = {i * slice_pitch - 1 for i in range(nbits)}
        dist = 2
        for z in range(z_r + 2, z_last_drop + 1):
            if z in spine_tap_zs:
                m.set_block((x_gate - 1, y_sp - 1, z), Block.solid(), net=nen_net)
                m.set_block((x_gate - 1, y_sp, z), Block.dust(), net=nen_net)
                dist += 1
            elif dist >= 9 and z < z_last_drop:
                m.set_block((x_gate - 1, y_sp - 1, z), Block.glass())
                m.set_block((x_gate - 1, y_sp, z), Block.repeater(Direction.SOUTH, delay=1), net=nen_net)
                dist = 0
            else:
                m.set_block((x_gate - 1, y_sp - 1, z), Block.glass())
                m.set_block((x_gate - 1, y_sp, z), Block.dust(), net=nen_net)
                dist += 1

        for i in range(nbits):
            z_out = i * slice_pitch + 1
            z_rep = z_out - 1   # i*p + 0
            z_drop = z_out - 2  # i*p - 1
            y_act = y_fl + 1
            gate_net = f"alu_gate_{fname}_{i}"
            src_res_net = f"res_{fname}_{i}"

            m.set_block((x_gate, y_fl, z_drop), Block.glass())
            m.set_block((x_gate, y_act, z_drop), Block.solid(), net=nen_net)
            m.set_block((x_gate, y_act + 1, z_drop), Block.dust(), net=nen_net)
            m.set_block((x_gate, y_fl, z_rep), Block.glass())
            m.set_block((x_gate, y_act, z_rep), Block.repeater(Direction.SOUTH, delay=1), net=nen_net)
            m.set_block((x_gate, y_fl, z_out), Block.glass())
            m.set_block(
                (x_gate, y_act, z_out),
                Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
                net=gate_net,
            )
            m.allow_net_coupling(nen_net, gate_net)
            m.allow_net_coupling(src_res_net, gate_net)
    return op_dec, op3_pos
