"""Multi-floor 10-operation RV32I ALU dispatcher and spacious layout builder."""

from __future__ import annotations

from circuits.lib.legacy.arithmetic.adders import build_ripple_carry_adder
from circuits.lib.legacy.arithmetic.alu_spacious_collector import (
    wire_spacious_collector,
    wire_spacious_slt_sltu,
)
from circuits.lib.legacy.arithmetic.alu_spacious_ctrl import wire_spacious_control
from circuits.lib.arithmetic.ops import _build_torch_riser
from circuits.lib.legacy.arithmetic.shifter_planar import _build_unidirectional_shifter
from circuits.lib.common.gates import build_and_gate, build_or_gate, build_xor_gate
from circuits.lib.legacy.layout import LayoutConfig, resolve_layout
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def build_alu(
    width: int,
    *,
    slice_pitch: int | None = None,
    layout: LayoutConfig | str | None = None,
) -> Module:
    """Build a parameterized ``width``-bit ALU supporting all 10 RISC-V ``AluOp`` operations.

    Uses a multi-floor three-dimensional bit-sliced architecture (default ``slice_pitch = 6``
    compact, ``12`` spacious) with dedicated SLL and SRL/SRA shifters (optionally folded into
    3-floor vertical S-curves), East-corridor SLT/SLTU comparators, single-column West torch
    risers, and a comparator-gated downward wired-OR collector (compact switchback down-shaft
    or wide inspection staircase).

    Inputs:
    - ``a``, ``b``: ``width``-bit operand buses on y=1 (``signal_dir=EAST``)
    - ``op``: 4-bit opcode bus ``{funct7[5], funct3}`` (``signal_dir=SOUTH``)

    Outputs:
    - ``result``: ``width``-bit result bus on y=1 (``signal_dir=EAST``)
    - ``zero``: 1 when ``result == 0`` (``signal_dir=SOUTH``)
    - ``cout``: carry-out of the internal adder/subtractor
    - ``overflow``: signed arithmetic overflow of the internal adder/subtractor
    - ``negative``: sign bit ``result[width - 1]``
    """
    if width < 2 or (width & (width - 1)) != 0:
        raise ValueError("ALU width must be a power of two >= 2")

    cfg = resolve_layout(layout)
    eff_pitch = cfg.alu_slice_pitch if slice_pitch is None else slice_pitch
    if eff_pitch < 4:
        raise ValueError("ALU slice_pitch must be at least 4")
    if width >= 4 and (
        eff_pitch < 6
        or (
            cfg.alu_unified_core
            and cfg.alu_folded_shifter
            and cfg.alu_compact_collector
            and slice_pitch is None
        )
    ):
        from circuits.lib.legacy.arithmetic.alu_compact import build_compact_3d_alu

        return build_compact_3d_alu(width, slice_pitch=eff_pitch)
    if eff_pitch < 6:
        eff_pitch = 6
    slice_pitch = eff_pitch

    shamt_bits = width.bit_length() - 1
    folded = cfg.alu_folded_shifter and width >= 8
    compact_collector = cfg.alu_compact_collector
    m = Module(f"alu_{width}b")

    # Floor Y levels (all multiples of 4 so West torch risers preserve polarity):
    Y_AND = 0    # active plane y=1  (height 0..2)
    Y_OR = 4     # active plane y=5  (height 4..5)
    Y_XOR = 8    # active plane y=9  (height 8..10)
    Y_ADD = 12   # active plane y=13 (height 12..17)
    if folded:
        Y_SLL = 20       # 3-floor S-folded left shifter: y=20..43, output at y=37 (Y_SLL_OUT=36)
        Y_SLL_OUT = 36
        Y_SR = 44        # 3-floor S-folded right shifter: y=44..67, output at y=61 (Y_SR_OUT=60)
        Y_SR_OUT = 60
        Y_SLT = 20       # bit 0 in open East corridor: active plane y=21
        Y_SLTU = 28      # bit 0 in open East corridor: active plane y=29
    else:
        Y_SLL = 20       # flat left shifter: y=20..27, output at y=21
        Y_SLL_OUT = 20
        Y_SR = 28        # flat right shifter: y=28..35, output at y=29
        Y_SR_OUT = 28
        Y_SLT = 36       # active plane y=37
        Y_SLTU = 44      # active plane y=45

    sh_left = _build_unidirectional_shifter(
        width, left=True, slice_pitch=slice_pitch, folded=folded, layout=cfg
    )
    sh_right = _build_unidirectional_shifter(
        width, left=False, slice_pitch=slice_pitch, folded=folded, layout=cfg
    )
    shl_bounds = sh_left.bounds()
    shr_bounds = sh_right.bounds()
    assert shl_bounds is not None and shr_bounds is not None
    sh_max_x = max(shl_bounds[1].x, shr_bounds[1].x)

    adder = build_ripple_carry_adder(
        width, slice_pitch=slice_pitch, layout=cfg, include_zero=False
    )
    x_adder = 18
    adder_bounds = adder.bounds()
    assert adder_bounds is not None
    adder_end_x = x_adder + adder_bounds[1].x

    x_open = max(8 + sh_max_x, adder_end_x)
    x_gate = x_open + 18

    # Place shifters early so we know exact per-stage shamt Y coordinates for West risers!
    shl_inst = m.place(sh_left, at=(8, Y_SLL, 0), name="shl")
    shr_inst = m.place(sh_right, at=(8, Y_SR, 0), name="shr")
    shl_shamt_pins = shl_inst.bus_positions("shamt")
    shr_shamt_pins = shr_inst.bus_positions("shamt")
    last_s = shamt_bits - 1

    # --- 1. West vertical torch-tower fanout for a[0..W-1] and b[0..W-1] ---
    a_in_positions: list[Vec3] = []
    b_in_positions: list[Vec3] = []

    for i in range(width):
        z_a = i * slice_pitch
        z_out = z_a + 1
        z_b = z_a + 2
        a_in_positions.append(Vec3(0, 1, z_a))
        b_in_positions.append(Vec3(0, 1, z_b))

        _build_torch_riser(
            m,
            x_in=0,
            y_start=1,
            z=z_a,
            target_ys=[Y_AND + 1, Y_OR + 1, Y_XOR + 1, Y_ADD + 1, Y_SLL + 1, Y_SR + 1],
            x_out=7,
            net=f"alu_a_{i}",
        )
        b_east_ys = {Y_AND + 1, Y_OR + 1, Y_XOR + 1, Y_ADD + 1}
        b_ys = list(b_east_ys)
        if i < shamt_bits:
            b_ys.extend([shl_shamt_pins[i].y + 1, shr_shamt_pins[i].y + 1])
        _build_torch_riser(
            m,
            x_in=0,
            y_start=1,
            z=z_b,
            target_ys=b_ys,
            x_out=7,
            net=f"alu_b_{i}",
            east_tap_ys=b_east_ys,
        )

        # Bitwise AND, OR, XOR at x = 8, z = z_a (inputs at z_a and z_b, out at z_out)
        g_and = m.place(build_and_gate(), at=(8, Y_AND, z_a), name=f"and_{i}")
        g_or = m.place(build_or_gate(), at=(8, Y_OR, z_a), name=f"or_{i}")
        g_xor = m.place(build_xor_gate(), at=(8, Y_XOR, z_a), name=f"xor_{i}")
        for g_name in (f"and_{i}", f"or_{i}", f"xor_{i}"):
            m.allow_net_coupling(f"alu_a_{i}", f"{g_name}.in_a")
            m.allow_net_coupling(f"alu_b_{i}", f"{g_name}.in_b")

        for g_inst, g_out_net, lane_net, y_fl in (
            (g_and, f"and_{i}.out", f"res_and_{i}", Y_AND + 1),
            (g_or, f"or_{i}.out", f"res_or_{i}", Y_OR + 1),
            (g_xor, f"xor_{i}.out", f"res_xor_{i}", Y_XOR + 1),
        ):
            ox = g_inst.port_pos("out").x
            route_straight(
                m,
                (ox + 1, y_fl, z_out),
                Direction.EAST,
                (x_gate - 1) - (ox + 1),
                support=Block.glass(),
                repeater_interval=11,
                net=lane_net,
            )
            m.allow_net_coupling(g_out_net, lane_net)

        # Floor Y_ADD: XOR b[i] with is_sub -> adder.b[i], pass a[i] straight to adder.a[i]
        m.place(build_xor_gate(), at=(8, Y_ADD, z_b), name=f"binv_{i}")
        m.allow_net_coupling(f"alu_b_{i}", f"binv_{i}.in_a")
        route_straight(
            m,
            (8, Y_ADD + 1, z_a),
            Direction.EAST,
            (x_adder + 2) - 8,
            repeater_interval=11,
            net=f"alu_a_{i}",
        )
        m.allow_net_coupling(f"alu_a_{i}", f"adder.fa{i}.ha1.in_a")

        b_post_net = f"bpost_{i}"
        m.set_block((14, Y_ADD, z_b + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((14, Y_ADD + 1, z_b + 1), Block.dust(), net=b_post_net)
        m.set_block((14, Y_ADD, z_b), Block.solid(), allow_shared_solid=True)
        m.set_block((14, Y_ADD + 1, z_b), Block.dust(), net=b_post_net)
        route_straight(
            m,
            (15, Y_ADD + 1, z_b),
            Direction.EAST,
            (x_adder + 2) - 15,
            repeater_interval=11,
            dust_since_refresh=2,
            net=b_post_net,
        )
        m.allow_net_coupling(f"binv_{i}.out", b_post_net)
        m.allow_net_coupling(b_post_net, f"adder.fa{i}.ha1.in_b")

    # Place RippleCarryAdder on Floor Y_ADD
    adder_inst = m.place(adder, at=(x_adder, Y_ADD, 0), name="adder")

    t_neg_x = x_open + 3
    t_ovf_x = x_open + 5
    t_cout_x = x_open + 7

    for i, sp in enumerate(adder_inst.bus_positions("sum")):
        z_out = i * slice_pitch + 1
        s_net = f"res_add_{i}"
        if i < width - 1:
            # Step North 2 blocks from z_sum (i*p + 3) to z_out (i*p + 1) at sp.x + 1
            m.set_block((sp.x + 1, Y_ADD, sp.z), Block.solid(), allow_shared_solid=True)
            m.set_block((sp.x + 1, Y_ADD + 1, sp.z), Block.dust(), net=s_net)
            m.set_block((sp.x + 1, Y_ADD, sp.z - 1), Block.solid(), allow_shared_solid=True)
            m.set_block((sp.x + 1, Y_ADD + 1, sp.z - 1), Block.dust(), net=s_net)
            m.set_block((sp.x + 1, Y_ADD, z_out), Block.solid(), allow_shared_solid=True)
            m.set_block((sp.x + 1, Y_ADD + 1, z_out), Block.dust(), net=s_net)
            route_straight(
                m,
                (sp.x + 2, Y_ADD + 1, z_out),
                Direction.EAST,
                (x_gate - 1) - (sp.x + 2),
                support=Block.glass(),
                repeater_interval=11,
                dust_since_refresh=3,
                net=s_net,
            )
        else:
            # MSB sum stays on z_sum = (W-1)*p + 3 past t_cout_x (leaving z_out clear for cout!),
            # gets tapped South at t_neg_x for SLT, then jogs North to z_out at x_open + 9.
            x_jog = x_open + 9
            dist = 0
            for x in range(sp.x + 1, x_jog + 1):
                m.set_block((x, Y_ADD, sp.z), Block.glass())
                if x != t_neg_x and dist >= 10 and x < x_jog:
                    m.set_block((x, Y_ADD + 1, sp.z), Block.repeater(Direction.EAST, delay=1), net=s_net)
                    dist = 0
                else:
                    m.set_block((x, Y_ADD + 1, sp.z), Block.dust(), net=s_net)
                    dist += 1
            m.set_block((x_jog, Y_ADD, sp.z - 1), Block.glass())
            m.set_block((x_jog, Y_ADD + 1, sp.z - 1), Block.dust(), net=s_net)
            m.set_block((x_jog, Y_ADD, z_out), Block.glass())
            m.set_block((x_jog, Y_ADD + 1, z_out), Block.dust(), net=s_net)
            route_straight(
                m,
                (x_jog + 1, Y_ADD + 1, z_out),
                Direction.EAST,
                (x_gate - 1) - (x_jog + 1),
                support=Block.glass(),
                repeater_interval=10,
                dust_since_refresh=min(dist + 2, 10),
                net=s_net,
            )
        m.allow_net_coupling(f"adder.sum_{i}", s_net)

    # --- 2. Wire Dedicated SLL and SRL/SRA Shifters (outputs + shamt control) ---
    for sh_inst, sh_name, y_out_fl, res_prefix in (
        (shl_inst, "shl", Y_SLL_OUT, "res_sll"),
        (shr_inst, "shr", Y_SR_OUT, "res_sr"),
    ):
        for i in range(width):
            z_out = i * slice_pitch + 1
            if sh_name == "shl":
                m.allow_net_coupling(f"alu_a_{i}", f"shl.sh0.d{i}")
            else:
                m.allow_net_coupling(f"alu_a_{i}", f"shr.in_a_{i}")
            out_p = sh_inst.bus_positions("out")[i]
            sh_net = f"{res_prefix}_{i}"
            m.set_block((out_p.x + 1, y_out_fl, out_p.z), Block.glass())
            m.set_block((out_p.x + 1, y_out_fl + 1, out_p.z), Block.dust(), net=sh_net)
            m.set_block((out_p.x + 1, y_out_fl, z_out), Block.glass())
            m.set_block((out_p.x + 1, y_out_fl + 1, z_out), Block.dust(), net=sh_net)
            route_straight(
                m,
                (out_p.x + 2, y_out_fl + 1, z_out),
                Direction.EAST,
                (x_gate - 1) - (out_p.x + 2),
                support=Block.glass(),
                repeater_interval=11,
                dust_since_refresh=6,
                net=sh_net,
            )
            m.allow_net_coupling(f"{sh_name}.sh{last_s}.mux.out_{i}", sh_net)

        # Route b[0..shamt_bits-1] concentrically from West risers at y_hi = s_pin.y + 1
        # (group lane indices per distinct y_hi so folded floors share compact z_north = -4,-6,-8!)
        shamt_pins = sh_inst.bus_positions("shamt")
        per_y_count: dict[int, int] = {}
        for k in range(shamt_bits):
            z_b = k * slice_pitch + 2
            s_pin = shamt_pins[k]  # at (s_pin.x, s_pin.y, 0)
            y_hi = s_pin.y + 1
            lane_idx = per_y_count.get(y_hi, 0)
            per_y_count[y_hi] = lane_idx + 1

            sh_cnet = f"{sh_name}_shamt_{k}"
            x_west = -4 - 2 * lane_idx
            z_north = -4 - 2 * lane_idx

            m.set_block((1, y_hi - 1, z_b), Block.glass())
            m.set_block((1, y_hi, z_b), Block.repeater(Direction.WEST, delay=1), net=sh_cnet)
            m.allow_net_coupling(f"alu_b_{k}", sh_cnet)
            r1 = route_straight(
                m,
                (0, y_hi, z_b),
                Direction.WEST,
                0 - x_west,
                support=Block.glass(),
                repeater_interval=10,
                net=sh_cnet,
            )
            r2 = route_straight(
                m,
                (x_west, y_hi, z_b - 1),
                Direction.NORTH,
                (z_b - 1) - z_north,
                support=Block.glass(),
                repeater_interval=10,
                dust_since_refresh=r1.dust_since_refresh,
                net=sh_cnet,
            )
            r3 = route_straight(
                m,
                (x_west + 1, y_hi, z_north),
                Direction.EAST,
                s_pin.x - (x_west + 1),
                support=Block.glass(),
                repeater_interval=10,
                dust_since_refresh=r2.dust_since_refresh,
                net=sh_cnet,
            )
            r4 = route_straight(
                m,
                (s_pin.x, y_hi, z_north + 1),
                Direction.SOUTH,
                (-2) - (z_north + 1),
                support=Block.glass(),
                repeater_interval=9,
                dust_since_refresh=r3.dust_since_refresh,
                net=sh_cnet,
            )
            if r4.dust_since_refresh > 11:
                m.set_block(
                    (s_pin.x, y_hi, -3),
                    Block.repeater(Direction.SOUTH, delay=1),
                    net=sh_cnet,
                    allow_overwrite=True,
                )
            # Step 1 block South-Down from (s_pin.x, y_hi, -2) -> (s_pin.x, s_pin.y, -1) -> s_pin!
            m.set_block((s_pin.x, y_hi - 1, -2), Block.solid(), net=sh_cnet, allow_overwrite=True)
            m.set_block((s_pin.x, y_hi - 2, -1), Block.solid(), allow_shared_solid=True)
            m.set_block((s_pin.x, y_hi - 1, -1), Block.dust(), net=sh_cnet)
            m.allow_net_coupling(sh_cnet, f"{sh_name}.sh{k}.mux.sel_spine")

    # --- 3. SLT (negative XOR overflow) on Y_SLT & SLTU (NOT cout) on Y_SLTU in East Corridor ---
    wire_spacious_slt_sltu(
        m,
        adder_inst=adder_inst,
        width=width,
        slice_pitch=slice_pitch,
        x_open=x_open,
        x_gate=x_gate,
        t_neg_x=t_neg_x,
        t_ovf_x=t_ovf_x,
        t_cout_x=t_cout_x,
        Y_ADD=Y_ADD,
        Y_SLT=Y_SLT,
        Y_SLTU=Y_SLTU,
    )

    op_dec, op3_pos = wire_spacious_control(
        m,
        width=width,
        slice_pitch=slice_pitch,
        compact_collector=compact_collector,
        x_gate=x_gate,
        x_adder=x_adder,
        shr_inst=shr_inst,
        Y_AND=Y_AND,
        Y_OR=Y_OR,
        Y_XOR=Y_XOR,
        Y_ADD=Y_ADD,
        Y_SLL_OUT=Y_SLL_OUT,
        Y_SR=Y_SR,
        Y_SR_OUT=Y_SR_OUT,
        Y_SLT=Y_SLT,
        Y_SLTU=Y_SLTU,
    )
    result_positions, zero_pos = wire_spacious_collector(
        m,
        width=width,
        slice_pitch=slice_pitch,
        compact_collector=compact_collector,
        x_gate=x_gate,
        Y_AND=Y_AND,
        Y_OR=Y_OR,
        Y_XOR=Y_XOR,
        Y_ADD=Y_ADD,
        Y_SLL_OUT=Y_SLL_OUT,
        Y_SR_OUT=Y_SR_OUT,
        Y_SLT=Y_SLT,
        Y_SLTU=Y_SLTU,
    )

    # Expose ports and buses
    op_positions = list(op_dec.bus_positions("addr")) + [op3_pos]
    m.add_bus("a", a_in_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("b", b_in_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("op", op_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("result", result_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("zero", zero_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("cout", adder_inst.port_pos("cout"), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("overflow", adder_inst.port_pos("overflow"), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("negative", result_positions[-1], PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
