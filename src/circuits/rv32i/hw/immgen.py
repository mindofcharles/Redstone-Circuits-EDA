"""Three-dimensional Redstone RV32I 5-format immediate generator."""

from __future__ import annotations

from circuits.lib.interconnect import build_crossbar
from circuits.lib.memory import build_rom
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3

# Format codes for imm_fmt[2:0]:
IMM_FMT_I = 0
IMM_FMT_S = 1
IMM_FMT_B = 2
IMM_FMT_U = 3
IMM_FMT_J = 4

# 11 active-LOW disable rows (~sel_r = 0 when row r is active, 15 when inactive):
_ROW_I = 0
_ROW_S = 1
_ROW_IJ = 2
_ROW_SB = 3
_ROW_NOT_U = 4
_ROW_IS = 5
_ROW_B = 6
_ROW_J = 7
_ROW_UJ = 8
_ROW_ISB = 9
_ROW_U = 10
_NUM_ROWS = 11


def _build_disable_rom_words() -> list[int]:
    """8-entry ROM indexed by imm_fmt[2:0] outputting active-LOW disable bits for 11 groups."""
    words: list[int] = []
    for fmt in range(8):
        active = {
            _ROW_I: fmt == IMM_FMT_I,
            _ROW_S: fmt == IMM_FMT_S,
            _ROW_IJ: fmt in (IMM_FMT_I, IMM_FMT_J),
            _ROW_SB: fmt in (IMM_FMT_S, IMM_FMT_B),
            _ROW_NOT_U: fmt in (IMM_FMT_I, IMM_FMT_S, IMM_FMT_B, IMM_FMT_J),
            _ROW_IS: fmt in (IMM_FMT_I, IMM_FMT_S),
            _ROW_B: fmt == IMM_FMT_B,
            _ROW_J: fmt == IMM_FMT_J,
            _ROW_UJ: fmt in (IMM_FMT_U, IMM_FMT_J),
            _ROW_ISB: fmt in (IMM_FMT_I, IMM_FMT_S, IMM_FMT_B),
            _ROW_U: fmt == IMM_FMT_U,
        }
        bits = 0
        for row, is_on in active.items():
            # Active-LOW disable: bit = 1 means BLOCK comparator (format NOT active).
            if not is_on:
                bits |= 1 << row
        words.append(bits)
    return words


def _imm_terms() -> list[tuple[int, int, int]]:
    """Return list of ``(out_bit, inst_bit, disable_row)`` terms for imm[0..30].

    Note: ``imm[31]`` is unconditionally ``inst[31]`` and handled directly.
    """
    terms: list[tuple[int, int, int]] = []
    # Bit 0: I -> inst[20], S -> inst[7]
    terms.append((0, 20, _ROW_I))
    terms.append((0, 7, _ROW_S))
    # Bits 1..4: IJ -> inst[20+k], SB -> inst[7+k]
    for k in range(1, 5):
        terms.append((k, 20 + k, _ROW_IJ))
        terms.append((k, 7 + k, _ROW_SB))
    # Bits 5..10: notU -> inst[20+k]
    for k in range(5, 11):
        terms.append((k, 20 + k, _ROW_NOT_U))
    # Bit 11: IS -> inst[31], B -> inst[7], J -> inst[20]
    terms.append((11, 31, _ROW_IS))
    terms.append((11, 7, _ROW_B))
    terms.append((11, 20, _ROW_J))
    # Bits 12..19: UJ -> inst[k], ISB -> inst[31]
    for k in range(12, 20):
        terms.append((k, k, _ROW_UJ))
        terms.append((k, 31, _ROW_ISB))
    # Bits 20..30: U -> inst[k], notU -> inst[31]
    for k in range(20, 31):
        terms.append((k, k, _ROW_U))
        terms.append((k, 31, _ROW_NOT_U))
    return terms


def build_rv32i_immgen() -> Module:
    """Build the 3D Redstone RV32I 5-format immediate generator.

    Inputs:
    - ``inst_hi`` (25-bit bus, ``signal_dir=EAST``): ``inst[7..31]`` (``inst_hi[0] == inst[7]``)
    - ``imm_fmt`` (3-bit bus, ``signal_dir=SOUTH``): ``0=I, 1=S, 2=B, 3=U, 4=J``

    Output:
    - ``imm`` (32-bit bus, ``signal_dir=EAST``): sign-extended 32-bit immediate
    """
    # Build 25 -> 58 zero-crosstalk crossbar (input pitch 3, output pitch 5) at x = 0!
    m = Module("rv32i_immgen")
    terms = _imm_terms()
    num_gated = len(terms)
    num_lanes = num_gated + 1
    in_zs = [i * 3 for i in range(25)]
    out_zs = [j * 5 for j in range(num_lanes)]
    mapping = [inst_bit - 7 for (_, inst_bit, _) in terms] + [31 - 7]
    routes = [(in_zs[src_i], out_zs[j], f"ig_in_{src_i}") for j, src_i in enumerate(mapping)]
    cb = build_crossbar(m, x_in=0, y_base=1, routes=routes)
    x_cb_out = cb.exit_x

    # Place 8x11 disable ROM North of z = 0, with col_pitch = 6 so ROM data columns ALIGN
    # directly onto x_sp[r] = rom_col_x[r]!!
    dis_rom_unit = build_rom(_build_disable_rom_words(), width=_NUM_ROWS, col_pitch=6)
    dis_bounds = dis_rom_unit.bounds()
    assert dis_bounds is not None
    rom_dz = dis_bounds[1].z - dis_bounds[0].z + 1
    # Place ROM so its first data col aligns at x >= x_cb_out + 4 and its South edge is at z = -12!
    tmp_rom = Module("_tmp")
    ti = tmp_rom.place(dis_rom_unit, at=(0, 0, 0), name="r")
    rom_d0_x = ti.bus_positions("data")[0].x
    rom_ox = (x_cb_out + 6) - rom_d0_x
    rom_oz = -12 - dis_bounds[1].z
    dis_rom = m.place(dis_rom_unit, at=(rom_ox, 0, rom_oz), name="fmt_rom")
    dis_outs = dis_rom.bus_positions("data")  # 11 columns at y = 0, z = -12, spaced by 6 in X!
    x_sp = [p.x for p in dis_outs]
    x_after_gates = x_sp[-1] + 6

    # Lift each disable column r from (x_sp[r], 0, -12) up +4 on GLASS to (x_sp[r], 4, -6),
    # then run South along x = x_sp[r], y = 4 across all lanes using row r!
    row_drop_zs: dict[int, set[int]] = {r: set() for r in range(_NUM_ROWS)}
    for j, (_, _, r) in enumerate(terms):
        row_drop_zs[r].add(out_zs[j] - 2)

    for r in range(_NUM_ROWS):
        xr = x_sp[r]
        rnet = f"dis_{r}"
        drop_zs = row_drop_zs[r]
        max_z = max(drop_zs)
        m.set_block((xr, -1, -11), Block.solid(), allow_shared_solid=True)
        m.set_block((xr, 0, -11), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
        m.allow_net_coupling(f"fmt_rom.bit_{r}", rnet)
        m.set_block((xr, -1, -10), Block.solid(), allow_shared_solid=True)
        m.set_block((xr, 0, -10), Block.dust(), net=rnet)
        # Climb 4 steps South on GLASS: (-9, y=1), (-8, y=2), (-7, y=3), (-6, y=4)
        for s in range(1, 5):
            m.set_block((xr, s - 1, -10 + s), Block.glass())
            m.set_block((xr, s, -10 + s), Block.dust(), net=rnet)
        m.set_block((xr, 3, -5), Block.glass())
        m.set_block((xr, 4, -5), Block.repeater(Direction.SOUTH, delay=1), net=rnet)

        dist = 0
        for z in range(-4, max_z + 1):
            if z in drop_zs:
                m.set_block((xr, 3, z), Block.solid(), net=rnet)
                m.set_block((xr, 4, z), Block.dust(), net=rnet)
                dist += 1
            elif dist >= 8 and z < max_z:
                m.set_block((xr, 3, z), Block.glass())
                m.set_block((xr, 4, z), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
                dist = 0
            else:
                m.set_block((xr, 3, z), Block.glass())
                m.set_block((xr, 4, z), Block.dust(), net=rnet)
                dist += 1

    # Route each gated lane j East through its comparator at x_comp = x_sp[r] + 2, then merge
    # multi-term bits into 32 clean East-facing output pins imm[0..31]!
    bit_to_lanes: dict[int, list[int]] = {k: [] for k in range(32)}
    for j, (out_bit, _, r) in enumerate(terms):
        zj = out_zs[j]
        xc = x_sp[r] + 2
        pre_net = f"ig_pre_{j}"
        post_net = f"ig_post_{j}"
        rnet = f"dis_{r}"
        bit_to_lanes[out_bit].append(j)

        # Connect crossbar output (x_cb_out, 1, zj) East to (xc - 2, 1, zj), then REPEATER(EAST) at xc - 1
        m.allow_net_coupling(f"ig_in_{mapping[j]}", pre_net)
        if xc - 2 >= x_cb_out + 1:
            route_straight(
                m,
                (x_cb_out + 1, 1, zj),
                Direction.EAST,
                (xc - 2) - (x_cb_out + 1),
                repeater_interval=10,
                net=pre_net,
            )
        m.set_block((xc - 1, 0, zj), Block.solid(), allow_shared_solid=True)
        m.set_block((xc - 1, 1, zj), Block.repeater(Direction.EAST, delay=1), net=pre_net)

        # Drop dis_r East from (x_sp[r], 4, zj - 2) -> (x_sp[r]+1, 3) -> (xc, 2) on SOLID(xc, 1, zj-2) -> REPEATER(SOUTH) at (xc, 1, zj-1)
        xr = x_sp[r]
        m.set_block((xr + 1, 2, zj - 2), Block.solid(), net=rnet)
        m.set_block((xr + 1, 3, zj - 2), Block.dust(), net=rnet)
        m.set_block((xc, 0, zj - 2), Block.solid(), allow_shared_solid=True)
        m.set_block((xc, 1, zj - 2), Block.solid(), net=rnet)
        m.set_block((xc, 2, zj - 2), Block.dust(), net=rnet)
        m.set_block((xc, 0, zj - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xc, 1, zj - 1), Block.repeater(Direction.SOUTH, delay=1), net=rnet)

        # Comparator(EAST, SUBTRACT) at (xc, 1, zj) -> REPEATER(EAST) at (xc + 1, 1, zj) -> East to x_after_gates
        m.set_block((xc, 0, zj), Block.solid(), allow_shared_solid=True)
        m.set_block((xc, 1, zj), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net=post_net)
        m.allow_net_coupling(pre_net, post_net)
        m.allow_net_coupling(rnet, post_net)

        m.set_block((xc + 1, 0, zj), Block.solid(), allow_shared_solid=True)
        m.set_block((xc + 1, 1, zj), Block.repeater(Direction.EAST, delay=1), net=post_net)
        if x_after_gates - 1 >= xc + 2:
            route_straight(
                m,
                (xc + 2, 1, zj),
                Direction.EAST,
                (x_after_gates - 1) - (xc + 2),
                repeater_interval=10,
                net=post_net,
            )

    # Lane 57 = direct bit 31 passthrough straight East to x_after_gates - 1
    j31 = num_gated
    z31 = out_zs[j31]
    bit_to_lanes[31].append(j31)
    net31 = f"ig_post_{j31}"
    m.allow_net_coupling(f"ig_in_{mapping[j31]}", net31)
    m.set_block((x_cb_out + 1, 0, z31), Block.solid(), allow_shared_solid=True)
    m.set_block((x_cb_out + 1, 1, z31), Block.repeater(Direction.EAST, delay=1), net=net31)
    route_straight(
        m,
        (x_cb_out + 2, 1, z31),
        Direction.EAST,
        (x_after_gates - 1) - (x_cb_out + 2),
        repeater_interval=10,
        net=net31,
    )

    # Merge each bit k's contiguous lanes (1..3 consecutive lanes!) into a single East output pin!
    # Because terms are ordered strictly by out_bit (0..31), every bit k's lanes are contiguous in Z!
    x_merge = x_after_gates + 1
    x_out = x_merge + 2
    imm_positions: list[Vec3] = []
    for k in range(32):
        lanes = bit_to_lanes[k]
        out_net = f"imm_{k}"
        z_min = out_zs[lanes[0]]
        z_max = out_zs[lanes[-1]]
        for j in lanes:
            zj = out_zs[j]
            m.set_block((x_after_gates, 0, zj), Block.solid(), allow_shared_solid=True)
            m.set_block((x_after_gates, 1, zj), Block.repeater(Direction.EAST, delay=1), net=f"ig_post_{j}")
            m.allow_net_coupling(f"ig_post_{j}", out_net)
        # Vertical North-South merge bar at x_merge spanning z_min..z_max (max span = 10 blocks!)
        for z in range(z_min, z_max + 1):
            m.set_block((x_merge, 0, z), Block.solid(), allow_shared_solid=True)
            m.set_block((x_merge, 1, z), Block.dust(), net=out_net)
        # Output pin at (x_out, 1, z_min) boosted by REPEATER(EAST) at (x_merge + 1, 1, z_min)
        m.set_block((x_merge + 1, 0, z_min), Block.solid(), allow_shared_solid=True)
        m.set_block((x_merge + 1, 1, z_min), Block.repeater(Direction.EAST, delay=1), net=out_net)
        m.set_block((x_out, 0, z_min), Block.solid(), allow_shared_solid=True)
        m.set_block((x_out, 1, z_min), Block.dust(), net=out_net)
        imm_positions.append(Vec3(x_out, 1, z_min))

    m.add_bus("inst_hi", [Vec3(0, 1, z) for z in in_zs], PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("imm_fmt", dis_rom.bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("imm", imm_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
