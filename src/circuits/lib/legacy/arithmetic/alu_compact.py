"""Compact three-dimensional RV32I 10-operation ALU top-level assembly."""

from __future__ import annotations

from circuits.lib.legacy.arithmetic.alu_compact_shaft import wire_compact_alu_outputs
from circuits.lib.legacy.arithmetic.alu_control import build_alu_control_pla
from circuits.lib.legacy.arithmetic.alu_core import build_unified_alu_core
from circuits.lib.arithmetic.ops import _build_vertical_torch_riser_clean
from circuits.lib.legacy.arithmetic.shifter_compact import build_compact_shifter_3d
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


def build_compact_3d_alu(
    width: int,
    *,
    slice_pitch: int = 4,
) -> Module:
    """Build a true-3D monolithic RV32I 10-operation ALU with zero dead-end wires.

    Architecture (all stacked vertically at ``slice_pitch = 4``):
    - **Base (``y = 0..8``)**: ``build_unified_alu_core`` computes ``ADD, SUB, XOR, AND, OR,
      SLT, SLTU`` (and masks to 0 during shifts) in a single 9-block-tall slab.
    - **North Control PLA (``y = 0..10, z = -16..-5``)**: ``build_alu_control_pla`` decodes
      4-bit ``op`` directly into all 9 control signals using 2-tier glass diodes.
    - **Middle (``y = 12..``)**: ``build_compact_shifter_3d(left=True)`` (hold-bypass 3D SLL,
      3-floor S-folded for ``width >= 8``).
    - **Upper (``y = 20`` or ``32..``)**: ``build_compact_shifter_3d(left=False)`` (hold-bypass
      3D SRL/SRA, 3-floor S-folded for ``width >= 8``).
    - **East Collector**: comparator output gates + 7-wide switchback down-shaft merging
      ``shr``, ``shl``, and ``core`` onto ``result[i]``, plus a flush ``zero`` NOR flag at
      ``y = 4`` on the South face.

    Ports match ``build_alu`` so ``RedCore-8``, ``RV32I``, and ``cli.export`` work
    without any wiring changes.
    """
    if width < 4 or (width & (width - 1)) != 0:
        raise ValueError("width must be a power of two >= 4")
    if slice_pitch < 4:
        raise ValueError("slice_pitch must be at least 4")

    p = slice_pitch
    shamt_bits = width.bit_length() - 1
    use_fold = shamt_bits >= 3
    x_core = 8 if shamt_bits <= 3 else 10
    y_sll = 12
    y_sr = 32 if use_fold else 20

    m = Module(f"alu3d_{width}b")

    # 1. Core compute units + 2-tier North control PLA
    core = m.place(build_unified_alu_core(width, slice_pitch=p), at=(x_core, 0, 0), name="core")
    pla = m.place(build_alu_control_pla(), at=(x_core, 0, -16), name="op_dec")
    shl = m.place(
        build_compact_shifter_3d(width, left=True, slice_pitch=p, folded=use_fold),
        at=(x_core, y_sll, 0),
        name="shl",
    )
    shr = m.place(
        build_compact_shifter_3d(width, left=False, slice_pitch=p, folded=use_fold),
        at=(x_core, y_sr, 0),
        name="shr",
    )

    y_shl_in = y_sll + 1
    y_shr_in = y_sr + 1
    y_shl_out = shl.bus_positions("out")[0].y
    y_shr_out = shr.bus_positions("out")[0].y
    x_shl_out = shl.bus_positions("out")[0].x
    x_shr_out = shr.bus_positions("out")[0].x

    # 2. Wire PLA outputs (z = -5) into UnifiedCore control spines (z = -3) across z = -4
    # is_sub: (x_core, 4, -5) -> (x_core, 4, -3)
    m.set_block((x_core, 3, -4), Block.glass())
    m.set_block((x_core, 4, -4), Block.dust(), net="ctrl_is_sub")
    m.allow_net_coupling("op_dec.out_is_sub", "ctrl_is_sub")
    m.allow_net_coupling("ctrl_is_sub", "core.is_sub")

    # n_en_cin: (x_core + 30, 4, -5) -> (x_core + 30, 4, -3)
    m.set_block((x_core + 30, 3, -4), Block.glass())
    m.set_block((x_core + 30, 4, -4), Block.dust(), net="ctrl_n_en_cin")
    m.allow_net_coupling("op_dec.out_n_en_cin", "ctrl_n_en_cin")
    m.allow_net_coupling("ctrl_n_en_cin", "core.n_en_cin")

    # n_en_s: (x_core + 34, 4, -5) -> step down East to (x_core + 39, 3, -4) -> (x_core + 39, 3, -3)
    m.set_block((x_core + 34, 3, -4), Block.solid(), net="ctrl_n_en_s")
    m.set_block((x_core + 34, 4, -4), Block.dust(), net="ctrl_n_en_s")
    for x in range(x_core + 35, x_core + 40):
        m.set_block((x, 2, -4), Block.glass())
        m.set_block((x, 3, -4), Block.dust(), net="ctrl_n_en_s")
    m.allow_net_coupling("op_dec.out_n_en_s", "ctrl_n_en_s")
    m.allow_net_coupling("ctrl_n_en_s", "core.n_en_s")

    # n_en_g: (x_core + 38, 8, -5) -> (x_core + 38..39, 8, -4) -> (x_core + 39, 8, -3)
    for x in (x_core + 38, x_core + 39):
        m.set_block((x, 7, -4), Block.glass())
        m.set_block((x, 8, -4), Block.dust(), net="ctrl_n_en_g")
    m.allow_net_coupling("op_dec.out_n_en_g", "ctrl_n_en_g")
    m.allow_net_coupling("ctrl_n_en_g", "core.n_en_g")

    # n_en_sltu: (x_core + 41, 8, -5) -> (x_core + 41, 8, -4) -> (x_core + 41, 8, -3)
    m.set_block((x_core + 41, 7, -4), Block.glass())
    m.set_block((x_core + 41, 8, -4), Block.dust(), net="ctrl_n_en_sltu")
    m.allow_net_coupling("op_dec.out_n_en_sltu", "ctrl_n_en_sltu")
    m.allow_net_coupling("ctrl_n_en_sltu", "core.n_en_sltu")

    # n_en_slt: (x_core + 44, 8, -5) -> (x_core + 44..43, 8, -4) -> (x_core + 43, 8, -3)
    for x in (x_core + 44, x_core + 43):
        m.set_block((x, 7, -4), Block.glass())
        m.set_block((x, 8, -4), Block.dust(), net="ctrl_n_en_slt")
    m.allow_net_coupling("op_dec.out_n_en_slt", "ctrl_n_en_slt")
    m.allow_net_coupling("ctrl_n_en_slt", "core.n_en_slt")

    # arith (= op[3]): op_dec.arith at (x_core - 2, 1, -8) -> West to x=0 -> non-inverting torch
    # tower up to y_shr_in at (0, 1..y_shr_in, -8) -> South along x=0, y=y_shr_in (clear of a/b!)
    # -> East into shr.arith!
    arith_dst = shr.port_pos("arith")
    arith_src = pla.port_pos("arith")
    if arith_src.x - 1 >= 2:
        route_straight(
            m,
            (arith_src.x - 1, 1, arith_src.z),
            Direction.WEST,
            (arith_src.x - 1) - 2,
            repeater_interval=10,
            net="ctrl_arith",
        )
    m.set_block((1, 0, arith_src.z), Block.solid(), allow_shared_solid=True)
    m.set_block((1, 1, arith_src.z), Block.repeater(Direction.WEST, delay=1), net="ctrl_arith")
    m.set_block((0, 0, arith_src.z), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 1, arith_src.z), Block.solid(), net="ctrl_arith")
    for ys in range(1, y_shr_in, 2):
        m.set_block((0, ys + 1, arith_src.z), Block.torch(Direction.DOWN), net="ctrl_arith")
        m.set_block((0, ys + 2, arith_src.z), Block.solid(), net="ctrl_arith")
    m.set_block((0, y_shr_in - 1, arith_src.z + 1), Block.glass())
    m.set_block((0, y_shr_in, arith_src.z + 1), Block.repeater(Direction.SOUTH, delay=1), net="ctrl_arith")
    r_ar = route_straight(
        m,
        (0, y_shr_in, arith_src.z + 2),
        Direction.SOUTH,
        arith_dst.z - (arith_src.z + 2),
        support=Block.glass(),
        repeater_interval=10,
        net="ctrl_arith",
    )
    m.set_block((1, y_shr_in - 1, arith_dst.z), Block.glass())
    m.set_block((1, y_shr_in, arith_dst.z), Block.repeater(Direction.EAST, delay=1), net="ctrl_arith")
    if arith_dst.x - 1 >= 2:
        route_straight(
            m,
            (2, y_shr_in, arith_dst.z),
            Direction.EAST,
            (arith_dst.x - 1) - 2,
            support=Block.glass(),
            repeater_interval=10,
            net="ctrl_arith",
        )
    m.allow_net_coupling("op_dec.b3", "ctrl_arith")
    m.allow_net_coupling("ctrl_arith", "shr.fill_and.in_b")

    # 3. West input risers for a[0..W-1] and b[0..W-1] (zero dead-end stubs!)
    a_positions: list[Vec3] = []
    b_positions: list[Vec3] = []
    shl_shamts = shl.bus_positions("shamt")
    shr_shamts = shr.bus_positions("shamt")

    def _riser_y_for(sy: int) -> int:
        return 1 + ((sy - 1 + 3) // 4) * 4

    # Track slot index per riser Y so multiple shamt bits sharing one Y get distinct (x_lane, z_turn)
    yr_slot_counts: dict[int, int] = {}
    shamt_routes: list[tuple[int, int, Vec3, int, int, str]] = []
    for k in range(shamt_bits):
        for tag_sh, dst_pos, dst_net in (
            ("sll", shl_shamts[k], f"shl.sh{k}.mux.sel_spine"),
            ("sr", shr_shamts[k], f"shr.sh{k}.mux.sel_spine"),
        ):
            y_r = _riser_y_for(dst_pos.y)
            slot = yr_slot_counts.get(y_r, 0)
            yr_slot_counts[y_r] = slot + 1
            shamt_routes.append((k, y_r, dst_pos, slot, y_r - dst_pos.y, dst_net))

    b_riser_ys: dict[int, list[int]] = {}
    for k, y_r, _, _, _, _ in shamt_routes:
        b_riser_ys.setdefault(k, [1]).append(y_r)

    for i in range(width):
        za = i * p
        zb = za + 2
        anet = f"alu_a_{i}"
        bnet = f"alu_b_{i}"
        a_positions.append(Vec3(0, 1, za))
        b_positions.append(Vec3(0, 1, zb))

        _build_vertical_torch_riser_clean(
            m,
            x_in=0,
            y_start=1,
            z=za,
            target_ys=[1, y_shl_in, y_shr_in],
            x_out=x_core - 1,
            net=anet,
        )
        m.allow_net_coupling(anet, f"core.in_a_{i}")
        m.allow_net_coupling(anet, f"shl.sh0.d{i}")
        m.allow_net_coupling(anet, f"shr.in_a_{i}")

        if i in b_riser_ys:
            _build_vertical_torch_riser_clean(
                m,
                x_in=0,
                y_start=1,
                z=zb,
                target_ys=sorted(set(b_riser_ys[i])),
                x_out=x_core - 1,
                east_tap_ys={1},
                net=bnet,
            )
        else:
            m.set_block((0, 0, zb), Block.solid(), allow_shared_solid=True)
            m.set_block((0, 1, zb), Block.dust(), net=bnet)
            m.set_block((1, 0, zb), Block.solid(), allow_shared_solid=True)
            m.set_block((1, 1, zb), Block.repeater(Direction.EAST, delay=1), net=bnet)
            route_straight(m, (2, 1, zb), Direction.EAST, (x_core - 1) - 2, net=bnet)
        m.allow_net_coupling(bnet, f"core.in_b_{i}")

    # 4. Route shamt[0..shamt_bits-1] from b[k] riser towers North & East to shl/shr sel ports
    for k, y_r, dst_pos, slot, _dy, dst_net in shamt_routes:
        zb = k * p + 2
        bnet = f"alu_b_{k}"
        x_lane = 4 + 2 * slot
        y_lane = y_r + 2 * slot
        dy_eff = y_lane - dst_pos.y
        z_turn = -(dy_eff + 1)

        # Tap East out of SOLID(2, y_r, zb) and climb +2*slot East to (x_lane, y_lane, zb)
        m.set_block((3, y_r - 1, zb), Block.glass())
        m.set_block((3, y_r, zb), Block.repeater(Direction.EAST, delay=1), net=bnet)
        m.set_block((4, y_r - 1, zb), Block.glass())
        m.set_block((4, y_r, zb), Block.dust(), net=bnet)
        for step in range(1, 2 * slot + 1):
            m.set_block((4 + step, y_r + step - 1, zb), Block.glass())
            m.set_block((4 + step, y_r + step, zb), Block.dust(), net=bnet)

        # North along x = x_lane, y = y_lane from zb - 1 to z_turn
        route_straight(
            m,
            (x_lane, y_lane, zb - 1),
            Direction.NORTH,
            (zb - 1) - z_turn,
            support=Block.glass(),
            repeater_interval=10,
            dust_since_refresh=1 + 2 * slot,
            net=bnet,
        )
        # East along z = z_turn, y = y_lane from x_lane + 1 to dst_pos.x
        m.set_block((x_lane + 1, y_lane - 1, z_turn), Block.glass())
        m.set_block((x_lane + 1, y_lane, z_turn), Block.repeater(Direction.EAST, delay=1), net=bnet)
        if dst_pos.x >= x_lane + 2:
            r_e = route_straight(
                m,
                (x_lane + 2, y_lane, z_turn),
                Direction.EAST,
                dst_pos.x - (x_lane + 2),
                support=Block.glass(),
                repeater_interval=10,
                net=bnet,
            )
            if r_e.dust_since_refresh > 8 and dst_pos.x - 1 >= x_lane + 2:
                m.set_block(
                    (dst_pos.x - 1, y_lane, z_turn),
                    Block.repeater(Direction.EAST, delay=1),
                    net=bnet,
                    allow_overwrite=True,
                )

        # Descend dy_eff steps South from (dst_pos.x, y_lane, z_turn) -> (dst_pos.x, dst_pos.y, -1)
        m.set_block((dst_pos.x, y_lane - 1, z_turn), Block.solid(), net=bnet, allow_overwrite=True)
        for step in range(1, dy_eff):
            sy_s = y_lane - step
            sz_s = z_turn + step
            m.set_block((dst_pos.x, sy_s - 1, sz_s), Block.solid(), net=bnet)
            m.set_block((dst_pos.x, sy_s, sz_s), Block.dust(), net=bnet)
        m.set_block((dst_pos.x, dst_pos.y - 1, -1), Block.glass())
        m.set_block((dst_pos.x, dst_pos.y, -1), Block.repeater(Direction.SOUTH, delay=1), net=bnet)
        m.allow_net_coupling(bnet, dst_net)

    result_positions, zero_pos = wire_compact_alu_outputs(
        m,
        width=width,
        p=p,
        shamt_bits=shamt_bits,
        use_fold=use_fold,
        x_core=x_core,
        x_shl_out=x_shl_out,
        x_shr_out=x_shr_out,
        y_shl_out=y_shl_out,
        y_shr_out=y_shr_out,
    )

    m.add_bus("a", a_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("b", b_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("op", pla.bus_positions("op"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("result", result_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("zero", zero_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("cout", core.port_pos("cout"), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("overflow", core.port_pos("overflow"), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("negative", result_positions[-1], PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
