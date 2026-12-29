"""Compact 2-wide Hex-ROM control unit for RedCore-8 v2."""

from __future__ import annotations

from circuits.cpu8.hw.control import CTRL_ROM_WORDS
from circuits.lib.memory import build_hex_rom
from rsceda.hdl.floorplan import allow_pin
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3

# Bit positions matching CTRL_ROM_WORDS (21-bit micro-ROM).
_B_RF_WE = 0
_B_RAM_WE = 1
_B_OUT_WE = 2
_B_PC_WE = 3
_B_HALTED = 4
_B_ALU_B_SEL0 = 5
_B_ALU_B_SEL1 = 6
_B_WB_SEL0 = 7
_B_WB_SEL1 = 8
_B_ALU_OP3 = 9
_B_NPC_SEL1 = 10
_B_IS_ALU_0 = 11
_B_OP0_FORCE = 12
_B_IS_ALU_1 = 13
_B_OP1_FORCE = 14
_B_IS_ALU_2 = 15
_B_IS_BEQ = 16
_B_IS_BNE = 17
_B_IS_BLT_U = 18
_B_IS_BGE = 19
_B_IS_JALR = 20

_WIDTH = 21


def _place_under_gate_rail(
    m: Module,
    *,
    x_start: int,
    z_gate: int,
    tap_xs: list[int],
    rail_net: str,
    gate_net: str,
) -> Vec3:
    """Run an inverted control rail on ``y = -3, z = z_gate - 1`` lifting ``gate_net`` at ``tap_xs``."""
    m.allow_net_coupling(rail_net, gate_net)
    tap_set = set(tap_xs)
    max_x = max(tap_xs)
    m.set_block((x_start, -4, z_gate - 1), Block.solid(), allow_shared_solid=True)
    m.set_block((x_start, -3, z_gate - 1), Block.repeater(Direction.EAST, delay=1), net=rail_net)
    dist = 0
    for xx in range(x_start + 1, max_x + 1):
        m.set_block((xx, -4, z_gate - 1), Block.solid(), allow_shared_solid=True)
        if xx not in tap_set and dist >= 9 and xx < max_x:
            m.set_block((xx, -3, z_gate - 1), Block.repeater(Direction.EAST, delay=1), net=rail_net)
            dist = 0
        else:
            m.set_block((xx, -3, z_gate - 1), Block.dust(), net=rail_net)
            dist += 1
        if xx in tap_set:
            m.set_block((xx, -4, z_gate), Block.solid(), allow_shared_solid=True)
            m.set_block((xx, -3, z_gate), Block.target(), net=rail_net)
            m.set_block((xx, -2, z_gate), Block.torch(Direction.DOWN), net=gate_net)
            m.set_block((xx, -1, z_gate), Block.solid(), net=gate_net)
            m.set_block((xx, 0, z_gate), Block.dust(), net=gate_net)
    return Vec3(x_start, -3, z_gate - 1)


def _place_west_inverter(m: Module, *, x_in: int, z: int, in_net: str, out_net: str) -> Vec3:
    """Invert ``in_net`` at ``(x_in, -3, z)`` into ``out_net`` reaching ``(x_in + 4, -3, z)``."""
    m.allow_net_coupling(in_net, out_net)
    m.set_block((x_in, -4, z), Block.solid(), allow_shared_solid=True)
    m.set_block((x_in, -3, z), Block.repeater(Direction.EAST, delay=1), net=in_net)
    m.set_block((x_in + 1, -3, z), Block.solid(), net=in_net)
    m.set_block((x_in + 2, -4, z), Block.solid(), allow_shared_solid=True)
    m.set_block((x_in + 2, -3, z), Block.torch(Direction.WEST), net=out_net)
    m.set_block((x_in + 3, -4, z), Block.solid(), allow_shared_solid=True)
    m.set_block((x_in + 3, -3, z), Block.dust(), net=out_net)
    return Vec3(x_in, -3, z)


def build_cpu8_control_v2() -> Module:
    """Build a compact 2-wide Hex-ROM control unit for RedCore-8 v2.

    Matches ``build_cpu8_control`` port names and logic 100%:
    - Inputs: ``opcode`` (4-bit SOUTH), ``func`` (3-bit EAST), ``alu_zero`` (EAST),
      ``alu_res0`` (EAST), ``rst`` (EAST).
    - Outputs (South edge ``y = 0``, ``col_pitch = 2``): ``rf_we``, ``ram_we``, ``out_we``,
      ``pc_we``, ``halted``, ``alu_b_sel[0..1]``, ``wb_sel[0..1]``, ``alu_op[0..3]``,
      ``next_pc_sel[0..1]``.
    """
    m = Module("cpu8_ctrl_v2")
    rom_unit = build_hex_rom(CTRL_ROM_WORDS, _WIDTH, num_decks=4, align_pitch_2=True)
    rom = m.place(rom_unit, at=(0, 0, 0), name="ctrl_rom")
    rom_outs = rom.bus("data").positions
    z_rom = rom_outs[0].z  # 44
    col_xs = [p.x for p in rom_outs]  # 25, 27, ..., 65

    z_rst = z_rom + 3  # 47
    z_fn0 = z_rom + 6  # 50
    z_fn1 = z_rom + 9  # 53
    z_fn2 = z_rom + 12  # 56
    z_beq = z_rom + 15  # 59
    z_bne = z_rom + 18  # 62
    z_blt = z_rom + 21  # 65
    z_bge = z_rom + 24  # 68
    z_merge = z_rom + 27  # 71
    z_out = z_rom + 31  # 75

    # Per-column gate specification: col -> (z_gate, gate_net)
    col_gates: dict[int, tuple[int, str]] = {
        _B_RF_WE: (z_rst, "rst_g"),
        _B_RAM_WE: (z_rst, "rst_g"),
        _B_OUT_WE: (z_rst, "rst_g"),
        _B_IS_ALU_0: (z_fn0, "nfn0_g"),
        _B_IS_ALU_1: (z_fn1, "nfn1_g"),
        _B_IS_ALU_2: (z_fn2, "nfn2_g"),
        _B_IS_BEQ: (z_beq, "naz_g"),
        _B_IS_BNE: (z_bne, "az_g"),
        _B_IS_BLT_U: (z_blt, "nar0_g"),
        _B_IS_BGE: (z_bge, "ar0_g"),
    }

    # Neighboring columns that must use REPEATER(SOUTH) at a neighbor's gate Z to ignore side dust
    rep_guard: dict[int, set[int]] = {}
    for col, (zg, _) in col_gates.items():
        if col > 0 and (col - 1) not in col_gates:
            rep_guard.setdefault(col - 1, set()).add(zg)
        elif col > 0 and col_gates[col - 1][0] != zg:
            rep_guard.setdefault(col - 1, set()).add(zg)
        if col + 1 < _WIDTH and (col + 1) not in col_gates:
            rep_guard.setdefault(col + 1, set()).add(zg)
        elif col + 1 < _WIDTH and col_gates[col + 1][0] != zg:
            rep_guard.setdefault(col + 1, set()).add(zg)

    merge_stop_cols = {_B_OP0_FORCE, _B_OP1_FORCE, _B_IS_BEQ, _B_IS_BNE, _B_IS_BLT_U, _B_IS_BGE}
    merge_dst_cols = {_B_IS_ALU_0, _B_IS_ALU_1, _B_IS_JALR}

    # 1. Build all 21 Southbound columns at col_xs[b], y = 0
    for b in range(_WIDTH):
        x = col_xs[b]
        pre = f"c{b}_pre"
        post = f"c{b}_post"
        allow_pin(m, pre, rom_outs[b])

        gate_info = col_gates.get(b)
        stop_z = z_merge if b in merge_stop_cols else z_out
        guards = rep_guard.get(b, set())

        # Start at z_rom + 1 with REPEATER(SOUTH)
        m.set_block((x, -1, z_rom + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_rom + 1), Block.repeater(Direction.SOUTH, delay=1), net=pre)

        cur_net = pre
        dist = 0
        for zz in range(z_rom + 2, stop_z + 1):
            if gate_info is not None and zz == gate_info[0]:
                m.set_block((x, -1, zz), Block.glass())
                m.set_block(
                    (x, 0, zz),
                    Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
                    net=post,
                )
                m.allow_net_coupling(pre, post)
                m.allow_net_coupling(gate_info[1], post)
                cur_net = post
                dist = 0
                continue

            if b in merge_dst_cols and zz == z_merge + 2:
                # SOLID(x, 0, z_merge + 2) is strongly powered by REP(S) at z_merge + 1 and receives OR drop!
                m.set_block((x, 0, zz), Block.solid(), net=cur_net)
                dist = 0
                continue

            m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
            need_rep = (
                zz in guards
                or (gate_info is not None and zz in (gate_info[0] - 1, gate_info[0] + 1))
                or (b in merge_dst_cols and zz == z_merge + 1)
                or zz == stop_z
                or dist >= 10
            )
            if need_rep:
                m.set_block((x, 0, zz), Block.repeater(Direction.SOUTH, delay=1), net=cur_net)
                dist = 0
            else:
                m.set_block((x, 0, zz), Block.dust(), net=cur_net)
                dist += 1

    # 2. Build all 8 under-floor gate rails (y = -3) + West side inputs at x = 16..20
    x_rail = 20
    # rst: wants gate = rst -> rail = ~rst (invert at x = 16 -> 20)
    _place_under_gate_rail(
        m,
        x_start=x_rail,
        z_gate=z_rst,
        tap_xs=[col_xs[_B_RF_WE] + 1, col_xs[_B_OUT_WE] - 1],
        rail_net="nrst_r",
        gate_net="rst_g",
    )
    p_rst = _place_west_inverter(m, x_in=x_rail - 4, z=z_rst - 1, in_net="rst_in", out_net="nrst_r")

    # func[0..2]: want gate = ~func[k] -> rail = func[k] directly (NO inverter needed!)
    p_fn0 = _place_under_gate_rail(
        m, x_start=x_rail, z_gate=z_fn0, tap_xs=[col_xs[_B_IS_ALU_0] - 1], rail_net="fn0_r", gate_net="nfn0_g"
    )
    p_fn1 = _place_under_gate_rail(
        m, x_start=x_rail, z_gate=z_fn1, tap_xs=[col_xs[_B_IS_ALU_1] - 1], rail_net="fn1_r", gate_net="nfn1_g"
    )
    p_fn2 = _place_under_gate_rail(
        m, x_start=x_rail, z_gate=z_fn2, tap_xs=[col_xs[_B_IS_ALU_2] - 1], rail_net="fn2_r", gate_net="nfn2_g"
    )

    # alu_zero: feeds BEQ (wants gate = ~zero -> rail = zero) AND BNE (wants gate = zero -> rail = ~zero)
    _place_under_gate_rail(
        m, x_start=x_rail, z_gate=z_beq, tap_xs=[col_xs[_B_IS_BEQ] - 1], rail_net="az_r", gate_net="naz_g"
    )
    _place_under_gate_rail(
        m, x_start=x_rail, z_gate=z_bne, tap_xs=[col_xs[_B_IS_BNE] - 1], rail_net="naz_r", gate_net="az_g"
    )
    p_az = Vec3(x_rail - 6, -3, z_beq - 1)
    m.allow_net_coupling("az_in", "az_r")
    m.set_block((x_rail - 6, -4, z_beq - 1), Block.solid(), allow_shared_solid=True)
    m.set_block((x_rail - 6, -3, z_beq - 1), Block.repeater(Direction.EAST, delay=1), net="az_in")
    for xx in range(x_rail - 5, x_rail):
        m.set_block((xx, -4, z_beq - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xx, -3, z_beq - 1), Block.dust(), net="az_in")
    for zz in range(z_beq, z_bne):
        m.set_block((x_rail - 5, -4, zz), Block.solid(), allow_shared_solid=True)
        m.set_block((x_rail - 5, -3, zz), Block.dust(), net="az_in")
    _place_west_inverter(m, x_in=x_rail - 4, z=z_bne - 1, in_net="az_in", out_net="naz_r")

    # alu_res0: feeds BLT/BLTU (wants gate = ~res0 -> rail = res0) AND BGE (wants gate = res0 -> rail = ~res0)
    _place_under_gate_rail(
        m, x_start=x_rail, z_gate=z_blt, tap_xs=[col_xs[_B_IS_BLT_U] - 1], rail_net="ar0_r", gate_net="nar0_g"
    )
    _place_under_gate_rail(
        m, x_start=x_rail, z_gate=z_bge, tap_xs=[col_xs[_B_IS_BGE] - 1], rail_net="nar0_r", gate_net="ar0_g"
    )
    p_ar0 = Vec3(x_rail - 6, -3, z_blt - 1)
    m.allow_net_coupling("ar0_in", "ar0_r")
    m.set_block((x_rail - 6, -4, z_blt - 1), Block.solid(), allow_shared_solid=True)
    m.set_block((x_rail - 6, -3, z_blt - 1), Block.repeater(Direction.EAST, delay=1), net="ar0_in")
    for xx in range(x_rail - 5, x_rail):
        m.set_block((xx, -4, z_blt - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xx, -3, z_blt - 1), Block.dust(), net="ar0_in")
    for zz in range(z_blt, z_bge):
        m.set_block((x_rail - 5, -4, zz), Block.solid(), allow_shared_solid=True)
        m.set_block((x_rail - 5, -3, zz), Block.dust(), net="ar0_in")
    _place_west_inverter(m, x_in=x_rail - 4, z=z_bge - 1, in_net="ar0_in", out_net="nar0_r")

    # 3. Three zero-backfeed elevated diode OR-merges at z_merge .. z_merge + 2!
    #    (a) col 12 -> col 11, (b) col 14 -> col 13:
    for src_c, dst_c in ((_B_OP0_FORCE, _B_IS_ALU_0), (_B_OP1_FORCE, _B_IS_ALU_1)):
        xs = col_xs[src_c]
        xd = col_xs[dst_c]
        snet = f"c{src_c}_pre"
        dnet = f"c{dst_c}_post"
        m.allow_net_coupling(snet, dnet)
        # REP(S)(xs, 0, z_merge) -> SOLID(xs, 0, z_merge + 1) -> DUST(xs, 1, z_merge + 1)
        # -> DUST(xs, 2, z_merge + 2) -> DUST(xs - 1, 2, z_merge + 2) -> DUST(xd, 1, z_merge + 2) on SOLID(xd, 0, z_merge + 2)!
        m.set_block((xs, 0, z_merge + 1), Block.solid(), net=snet)
        m.set_block((xs, 1, z_merge + 1), Block.dust(), net=snet)
        m.set_block((xs, 1, z_merge + 2), Block.glass())
        m.set_block((xs, 2, z_merge + 2), Block.dust(), net=snet)
        m.set_block((xs - 1, 1, z_merge + 2), Block.solid(), net=snet)
        m.set_block((xs - 1, 2, z_merge + 2), Block.dust(), net=snet)
        m.set_block((xd, 1, z_merge + 2), Block.dust(), net=snet)

    #    (c) cols 16, 17, 18, 19 -> East bar at y = 2, z = z_merge + 2 -> drops onto SOLID(col20, 0, z_merge + 2)!
    br_net = "br_or_bar"
    m.allow_net_coupling(br_net, f"c{_B_IS_JALR}_pre")
    br_cols = (_B_IS_BEQ, _B_IS_BNE, _B_IS_BLT_U, _B_IS_BGE)
    for c in br_cols:
        xc = col_xs[c]
        snet = f"c{c}_post"
        m.allow_net_coupling(snet, br_net)
        m.set_block((xc, 0, z_merge + 1), Block.solid(), net=snet)
        m.set_block((xc, 1, z_merge + 1), Block.dust(), net=snet)
    x_br_lo = col_xs[_B_IS_BEQ]
    x_jalr = col_xs[_B_IS_JALR]
    for xx in range(x_br_lo, x_jalr):
        is_drop = xx == x_jalr - 1
        m.set_block(
            (xx, 1, z_merge + 2),
            Block.solid() if is_drop else Block.glass(),
            net=br_net if is_drop else None,
            allow_shared_solid=True,
        )
        m.set_block((xx, 2, z_merge + 2), Block.dust(), net=br_net)
    m.set_block((x_jalr, 1, z_merge + 2), Block.dust(), net=br_net)

    # Expose ports (identical names to build_cpu8_control)
    m.add_bus("opcode", rom.bus("addr").positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("func", [p_fn0, p_fn1, p_fn2], PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("alu_zero", p_az, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("alu_res0", p_ar0, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("rst", p_rst, PortDirection.INPUT, signal_dir=Direction.EAST)

    def out_p(col: int) -> Vec3:
        return Vec3(col_xs[col], 0, z_out)

    m.add_port("rf_we", out_p(_B_RF_WE), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("ram_we", out_p(_B_RAM_WE), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("out_we", out_p(_B_OUT_WE), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("pc_we", out_p(_B_PC_WE), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("halted", out_p(_B_HALTED), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("alu_b_sel", [out_p(_B_ALU_B_SEL0), out_p(_B_ALU_B_SEL1)], PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("wb_sel", [out_p(_B_WB_SEL0), out_p(_B_WB_SEL1)], PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus(
        "alu_op",
        [out_p(_B_IS_ALU_0), out_p(_B_IS_ALU_1), out_p(_B_IS_ALU_2), out_p(_B_ALU_OP3)],
        PortDirection.OUTPUT,
        signal_dir=Direction.SOUTH,
    )
    m.add_bus(
        "next_pc_sel",
        [out_p(_B_IS_JALR), out_p(_B_NPC_SEL1)],
        PortDirection.OUTPUT,
        signal_dir=Direction.SOUTH,
    )
    return m


__all__ = ["build_cpu8_control_v2"]
