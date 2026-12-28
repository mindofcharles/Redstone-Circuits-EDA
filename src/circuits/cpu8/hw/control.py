"""Three-dimensional Redstone PLA control unit for RedCore-8."""

from __future__ import annotations

from circuits.lib.memory import build_rom
from circuits.cpu8.sw.isa import Opcode
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3

# Bit positions inside the 16x21 control micro-ROM.
_B_RF_WE_RAW = 0
_B_RAM_WE_RAW = 1
_B_OUT_WE_RAW = 2
_B_PC_WE = 3
_B_HALTED = 4
_B_ALU_B_SEL0 = 5
_B_ALU_B_SEL1 = 6
_B_WB_SEL0 = 7
_B_WB_SEL1 = 8
_B_ALU_OP3 = 9
_B_NEXT_PC_SEL1 = 10
_B_IS_ALU_0 = 11
_B_ALU_OP0_FORCE = 12
_B_IS_ALU_1 = 13
_B_ALU_OP1_FORCE = 14
_B_IS_ALU_2 = 15
_B_IS_BEQ = 16
_B_IS_BNE = 17
_B_IS_BLT_U = 18
_B_IS_BGE = 19
_B_IS_JALR = 20

_CTRL_ROM_WIDTH = 21


def _build_ctrl_rom_words() -> list[int]:
    """Generate the 16-entry micro-ROM truth table indexed by 4-bit Opcode."""
    words: list[int] = []
    for raw_op in range(16):
        op = Opcode(raw_op)
        bits = 0

        def set_bit(idx: int, cond: bool) -> None:
            nonlocal bits
            if cond:
                bits |= 1 << idx

        is_alu = op in (Opcode.ALU0, Opcode.ALU1)
        set_bit(_B_RF_WE_RAW, op in (Opcode.ALU0, Opcode.ALU1, Opcode.LDI, Opcode.ADDI, Opcode.LD, Opcode.JAL, Opcode.JALR))
        set_bit(_B_RAM_WE_RAW, op is Opcode.ST)
        set_bit(_B_OUT_WE_RAW, op is Opcode.OUT)
        set_bit(_B_PC_WE, op is not Opcode.HALT)
        set_bit(_B_HALTED, op is Opcode.HALT)
        set_bit(_B_ALU_B_SEL0, op in (Opcode.ADDI, Opcode.LD, Opcode.JALR))
        set_bit(_B_ALU_B_SEL1, op is Opcode.ST)
        set_bit(_B_WB_SEL0, op in (Opcode.LD, Opcode.JAL, Opcode.JALR))
        set_bit(_B_WB_SEL1, op in (Opcode.LDI, Opcode.JAL, Opcode.JALR))
        set_bit(_B_ALU_OP3, op in (Opcode.ALU1, Opcode.BEQ, Opcode.BNE))
        set_bit(_B_NEXT_PC_SEL1, op in (Opcode.JAL, Opcode.JALR))
        set_bit(_B_IS_ALU_0, is_alu)
        set_bit(_B_ALU_OP0_FORCE, op is Opcode.BLTU)
        set_bit(_B_IS_ALU_1, is_alu)
        set_bit(_B_ALU_OP1_FORCE, op in (Opcode.BLT, Opcode.BLTU, Opcode.BGE))
        set_bit(_B_IS_ALU_2, is_alu)
        set_bit(_B_IS_BEQ, op is Opcode.BEQ)
        set_bit(_B_IS_BNE, op is Opcode.BNE)
        set_bit(_B_IS_BLT_U, op in (Opcode.BLT, Opcode.BLTU))
        set_bit(_B_IS_BGE, op is Opcode.BGE)
        set_bit(_B_IS_JALR, op is Opcode.JALR)

        words.append(bits)
    return words


CTRL_ROM_WORDS: tuple[int, ...] = tuple(_build_ctrl_rom_words())


def build_cpu8_control() -> Module:
    """Build the 3D Redstone PLA control unit for RedCore-8.

    Inputs:
    - ``opcode`` (4-bit bus, ``signal_dir=SOUTH``): ``inst[15:12]``
    - ``func`` (3-bit bus, ``signal_dir=EAST``): ``inst[2:0]``
    - ``alu_zero`` (1-bit, ``signal_dir=EAST``): ALU zero flag
    - ``alu_res0`` (1-bit, ``signal_dir=EAST``): ALU result LSB (for SLT/SLTU)
    - ``rst`` (1-bit, ``signal_dir=EAST``): synchronous reset (suppresses write enables)

    Outputs (all on the South edge, ``y = 0``, ``signal_dir=SOUTH``):
    - ``rf_we``, ``ram_we``, ``out_we``, ``pc_we``, ``halted``
    - ``alu_b_sel`` (2-bit), ``wb_sel`` (2-bit), ``alu_op`` (4-bit), ``next_pc_sel`` (2-bit)
    """
    m = Module("cpu8_control")
    rom_unit = build_rom(CTRL_ROM_WORDS, width=_CTRL_ROM_WIDTH, col_pitch=6)
    rom = m.place(rom_unit, at=(0, 0, 0), name="ctrl_rom")
    rom_outs = rom.bus_positions("data")
    z_rom = rom_outs[0].z
    col_xs = [p.x for p in rom_outs]

    # Gate Z positions (all strictly South of ctrl_rom, spaced by 4 in Z):
    z_rst = z_rom + 6
    z_fn0 = z_rom + 10
    z_fn1 = z_rom + 14
    z_fn2 = z_rom + 18
    z_beq = z_rom + 22
    z_bne = z_rom + 26
    z_blt = z_rom + 30
    z_bge = z_rom + 34
    z_merge = z_rom + 38
    z_out = z_rom + 42

    # Map each gated column to its comparator Z row and side-input net name.
    col_gates: dict[int, tuple[int, str]] = {
        _B_RF_WE_RAW: (z_rst, "rst_sp"),
        _B_RAM_WE_RAW: (z_rst, "rst_sp"),
        _B_OUT_WE_RAW: (z_rst, "rst_sp"),
        _B_IS_ALU_0: (z_fn0, "nfunc_0"),
        _B_IS_ALU_1: (z_fn1, "nfunc_1"),
        _B_IS_ALU_2: (z_fn2, "nfunc_2"),
        _B_IS_BEQ: (z_beq, "nalu_zero"),
        _B_IS_BNE: (z_bne, "alu_zero_sp"),
        _B_IS_BLT_U: (z_blt, "nalu_res0"),
        _B_IS_BGE: (z_bge, "alu_res0_sp"),
    }

    # Columns that merge into an adjacent OR bar at z_merge and stop there:
    merge_stop_cols = {
        _B_ALU_OP0_FORCE,
        _B_ALU_OP1_FORCE,
        _B_IS_BEQ,
        _B_IS_BNE,
        _B_IS_BLT_U,
        _B_IS_BGE,
    }

    # Build the 21 Southbound columns from z_rom + 1 down to z_out (or z_merge - 1).
    for b in range(_CTRL_ROM_WIDTH):
        x = col_xs[b]
        pre_net = f"c{b}_pre"
        post_net = f"c{b}_post"
        gate_info = col_gates.get(b)
        stop_z = (z_merge - 1) if b in merge_stop_cols else z_out

        # Entry repeater at z_rom + 1 boosts ROM output to strength 15.
        m.set_block((x, -1, z_rom + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_rom + 1), Block.repeater(Direction.SOUTH, delay=1), net=pre_net)
        m.allow_net_coupling(f"ctrl_rom.bit_{b}", pre_net)

        if gate_info is None:
            # Straight South run with periodic repeaters.
            route_straight(
                m,
                (x, 0, z_rom + 2),
                Direction.SOUTH,
                stop_z - (z_rom + 2),
                repeater_interval=10,
                net=pre_net,
            )
            if b in merge_stop_cols:
                # Isolate into merge bar with a repeater at z_merge - 1? Replace last dust if needed.
                pass
            continue

        z_g, side_net = gate_info
        # Run from z_rom + 2 to z_g - 2, then REPEATER(SOUTH) at z_g - 1 into COMPARATOR(SOUTH, SUBTRACT) at z_g.
        if z_g - 2 >= z_rom + 2:
            route_straight(
                m,
                (x, 0, z_rom + 2),
                Direction.SOUTH,
                (z_g - 2) - (z_rom + 2),
                repeater_interval=10,
                net=pre_net,
            )
        m.set_block((x, -1, z_g - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_g - 1), Block.repeater(Direction.SOUTH, delay=1), net=pre_net)
        m.set_block((x, -1, z_g), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (x, 0, z_g),
            Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
            net=post_net,
        )
        m.allow_net_coupling(pre_net, post_net)
        m.allow_net_coupling(side_net, post_net)

        # Boost comparator output immediately at z_g + 1.
        m.set_block((x, -1, z_g + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_g + 1), Block.repeater(Direction.SOUTH, delay=1), net=post_net)

        if stop_z >= z_g + 2:
            route_straight(
                m,
                (x, 0, z_g + 2),
                Direction.SOUTH,
                stop_z - (z_g + 2),
                repeater_interval=10,
                net=post_net,
            )

    # Helper to build an elevated East spine at y = 3, z = z_g - 1 with drops at target columns.
    def build_side_spine(
        *,
        z_g: int,
        target_cols: list[int],
        net: str,
        invert: bool,
        start_x: int = 0,
        feed_from_net: str | None = None,
    ) -> Vec3:
        z_sp = z_g - 1
        max_drop_x = max(col_xs[c] - 3 for c in target_cols)
        drop_xs = {col_xs[c] - 3 for c in target_cols}

        if invert:
            in_net = f"{net}_raw" if feed_from_net is None else feed_from_net
            if feed_from_net is None:
                m.set_block((start_x, 2, z_sp), Block.glass())
                m.set_block((start_x, 3, z_sp), Block.repeater(Direction.EAST, delay=1), net=in_net)
                m.set_block((start_x + 1, 2, z_sp), Block.glass())
                m.set_block((start_x + 1, 3, z_sp), Block.dust(), net=in_net)
            else:
                m.set_block((start_x, 2, z_sp), Block.glass())
                m.set_block((start_x, 3, z_sp), Block.dust(), net=in_net)
                m.set_block((start_x + 1, 2, z_sp), Block.glass())
                m.set_block((start_x + 1, 3, z_sp), Block.dust(), net=in_net)
            m.set_block((start_x + 2, 2, z_sp), Block.glass())
            m.set_block((start_x + 2, 3, z_sp), Block.target(), net=in_net)
            m.set_block((start_x + 3, 2, z_sp), Block.glass())
            m.set_block((start_x + 3, 3, z_sp), Block.torch(Direction.WEST), net=net)
            m.set_block((start_x + 4, 2, z_sp), Block.glass())
            m.set_block((start_x + 4, 3, z_sp), Block.repeater(Direction.EAST, delay=1), net=net)
            spine_x0 = start_x + 5
        else:
            if feed_from_net is None:
                m.set_block((start_x, 2, z_sp), Block.glass())
                m.set_block((start_x, 3, z_sp), Block.repeater(Direction.EAST, delay=1), net=net)
                spine_x0 = start_x + 1
            else:
                m.set_block((start_x, 2, z_sp), Block.glass())
                m.set_block((start_x, 3, z_sp), Block.repeater(Direction.EAST, delay=1), net=net)
                m.allow_net_coupling(feed_from_net, net)
                spine_x0 = start_x + 1

        dist = 0
        for x in range(spine_x0, max_drop_x + 1):
            if x in drop_xs:
                m.set_block((x, 2, z_sp), Block.solid(), net=net)
                m.set_block((x, 3, z_sp), Block.dust(), net=net)
                dist += 1
            elif dist >= 8 and x < max_drop_x:
                m.set_block((x, 2, z_sp), Block.glass())
                m.set_block((x, 3, z_sp), Block.repeater(Direction.EAST, delay=1), net=net)
                dist = 0
            else:
                m.set_block((x, 2, z_sp), Block.glass())
                m.set_block((x, 3, z_sp), Block.dust(), net=net)
                dist += 1

        # Drop from (x_c - 3, 3, z_sp) -> South to (x_c - 3, 2, z_g) -> East to (x_c - 2, 1, z_g)
        # on SOLID(x_c - 2, 0, z_g) -> REPEATER(EAST, 1) at (x_c - 1, 0, z_g) -> Comp side!
        for c in target_cols:
            xc = col_xs[c]
            m.set_block((xc - 3, 1, z_g), Block.solid(), net=net)
            m.set_block((xc - 3, 2, z_g), Block.dust(), net=net)
            m.set_block((xc - 2, -1, z_g), Block.solid(), allow_shared_solid=True)
            m.set_block((xc - 2, 0, z_g), Block.solid(), net=net)
            m.set_block((xc - 2, 1, z_g), Block.dust(), net=net)
            m.set_block((xc - 1, -1, z_g), Block.solid(), allow_shared_solid=True)
            m.set_block((xc - 1, 0, z_g), Block.repeater(Direction.EAST, delay=1), net=net)

        return Vec3(start_x, 3, z_sp)

    # 1. rst spine -> cols 0, 1, 2
    p_rst = build_side_spine(
        z_g=z_rst,
        target_cols=[_B_RF_WE_RAW, _B_RAM_WE_RAW, _B_OUT_WE_RAW],
        net="rst_sp",
        invert=False,
    )

    # 2. func[0..2] inverted spines -> cols 11, 13, 15
    p_fn0 = build_side_spine(z_g=z_fn0, target_cols=[_B_IS_ALU_0], net="nfunc_0", invert=True)
    p_fn1 = build_side_spine(z_g=z_fn1, target_cols=[_B_IS_ALU_1], net="nfunc_1", invert=True)
    p_fn2 = build_side_spine(z_g=z_fn2, target_cols=[_B_IS_ALU_2], net="nfunc_2", invert=True)

    # 3. alu_zero splits into z_beq - 1 (inverted -> col 16) and z_bne - 1 (uninverted -> col 17)
    p_alu_zero = Vec3(-2, 3, z_beq - 1)
    m.set_block((-2, 2, z_beq - 1), Block.glass())
    m.set_block((-2, 3, z_beq - 1), Block.repeater(Direction.EAST, delay=1), net="alu_zero_in")
    for z in range(z_beq - 1, z_bne):
        m.set_block((-1, 2, z), Block.glass())
        m.set_block((-1, 3, z), Block.dust(), net="alu_zero_in")
    build_side_spine(
        z_g=z_beq,
        target_cols=[_B_IS_BEQ],
        net="nalu_zero",
        invert=True,
        start_x=0,
        feed_from_net="alu_zero_in",
    )
    build_side_spine(
        z_g=z_bne,
        target_cols=[_B_IS_BNE],
        net="alu_zero_sp",
        invert=False,
        start_x=0,
        feed_from_net="alu_zero_in",
    )

    # 4. alu_res0 splits into z_blt - 1 (inverted -> col 18) and z_bge - 1 (uninverted -> col 19)
    p_alu_res0 = Vec3(-2, 3, z_blt - 1)
    m.set_block((-2, 2, z_blt - 1), Block.glass())
    m.set_block((-2, 3, z_blt - 1), Block.repeater(Direction.EAST, delay=1), net="alu_res0_in")
    for z in range(z_blt - 1, z_bge):
        m.set_block((-1, 2, z), Block.glass())
        m.set_block((-1, 3, z), Block.dust(), net="alu_res0_in")
    build_side_spine(
        z_g=z_blt,
        target_cols=[_B_IS_BLT_U],
        net="nalu_res0",
        invert=True,
        start_x=0,
        feed_from_net="alu_res0_in",
    )
    build_side_spine(
        z_g=z_bge,
        target_cols=[_B_IS_BGE],
        net="alu_res0_sp",
        invert=False,
        start_x=0,
        feed_from_net="alu_res0_in",
    )

    # 5. Wired-OR merge bars at z_merge (y = 0) using horizontal repeaters for zero backfeed:
    #   a) alu_op[0]: merge col 12 (alu_op0_force) West into col 11 (is_alu & func[0])
    #   b) alu_op[1]: merge col 14 (alu_op1_force) West into col 13 (is_alu & func[1])
    #   c) next_pc_sel[0]: merge cols 16, 17, 18, 19 East into col 20 (is_jalr)
    def merge_west_into(src_col: int, dst_col: int, dst_net: str, src_net: str) -> None:
        xs = col_xs[src_col]
        xd = col_xs[dst_col]
        # Place REPEATER(SOUTH) at (xs, 0, z_merge) -> dust West to (xd + 2) -> REPEATER(WEST) at (xd + 1, 0, z_merge)
        m.set_block((xs, -1, z_merge), Block.solid(), allow_shared_solid=True)
        m.set_block((xs, 0, z_merge), Block.dust(), net=src_net)
        for x in range(xd + 2, xs):
            m.set_block((x, -1, z_merge), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, z_merge), Block.dust(), net=src_net)
        m.set_block((xd + 1, -1, z_merge), Block.solid(), allow_shared_solid=True)
        m.set_block((xd + 1, 0, z_merge), Block.repeater(Direction.WEST, delay=1), net=src_net)
        m.allow_net_coupling(src_net, dst_net)

    merge_west_into(_B_ALU_OP0_FORCE, _B_IS_ALU_0, f"c{_B_IS_ALU_0}_post", f"c{_B_ALU_OP0_FORCE}_pre")
    merge_west_into(_B_ALU_OP1_FORCE, _B_IS_ALU_1, f"c{_B_IS_ALU_1}_post", f"c{_B_ALU_OP1_FORCE}_pre")

    # Branch OR bar at z_merge + 1 (y = 0): cols 16..19 feed through REPEATER(SOUTH) at z_merge
    # into a shared Eastbound bar at z_merge + 1 -> REPEATER(EAST) at (col20 - 1, 0, z_merge + 1) -> col 20!
    br_bar_net = "branch_or_bar"
    x_br_start = col_xs[_B_IS_BEQ]
    x_br_end = col_xs[_B_IS_JALR] - 2
    br_src_cols = (_B_IS_BEQ, _B_IS_BNE, _B_IS_BLT_U, _B_IS_BGE)
    br_src_xs = {col_xs[c] for c in br_src_cols}
    for c in br_src_cols:
        xc = col_xs[c]
        m.set_block((xc, -1, z_merge), Block.solid(), allow_shared_solid=True)
        m.set_block((xc, 0, z_merge), Block.repeater(Direction.SOUTH, delay=1), net=f"c{c}_post")
        m.allow_net_coupling(f"c{c}_post", br_bar_net)

    dist_br = 0
    for x in range(x_br_start, x_br_end + 1):
        m.set_block((x, -1, z_merge + 1), Block.solid(), allow_shared_solid=True)
        if x not in br_src_xs and dist_br >= 9 and x < x_br_end:
            m.set_block((x, 0, z_merge + 1), Block.repeater(Direction.EAST, delay=1), net=br_bar_net)
            dist_br = 0
        else:
            m.set_block((x, 0, z_merge + 1), Block.dust(), net=br_bar_net)
            dist_br += 1
    x_jalr = col_xs[_B_IS_JALR]
    m.set_block((x_jalr - 1, -1, z_merge + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((x_jalr - 1, 0, z_merge + 1), Block.repeater(Direction.EAST, delay=1), net=br_bar_net)
    m.allow_net_coupling(br_bar_net, f"c{_B_IS_JALR}_pre")

    # Expose inputs
    m.add_bus("opcode", rom.bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("func", [p_fn0, p_fn1, p_fn2], PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("alu_zero", p_alu_zero, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("alu_res0", p_alu_res0, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("rst", p_rst, PortDirection.INPUT, signal_dir=Direction.EAST)

    # Expose outputs on the South edge (y = 0, z = z_out)
    def out_pos(col: int) -> Vec3:
        return Vec3(col_xs[col], 0, z_out)

    m.add_port("rf_we", out_pos(_B_RF_WE_RAW), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("ram_we", out_pos(_B_RAM_WE_RAW), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("out_we", out_pos(_B_OUT_WE_RAW), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("pc_we", out_pos(_B_PC_WE), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("halted", out_pos(_B_HALTED), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("alu_b_sel", [out_pos(_B_ALU_B_SEL0), out_pos(_B_ALU_B_SEL1)], PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("wb_sel", [out_pos(_B_WB_SEL0), out_pos(_B_WB_SEL1)], PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus(
        "alu_op",
        [out_pos(_B_IS_ALU_0), out_pos(_B_IS_ALU_1), out_pos(_B_IS_ALU_2), out_pos(_B_ALU_OP3)],
        PortDirection.OUTPUT,
        signal_dir=Direction.SOUTH,
    )
    m.add_bus(
        "next_pc_sel",
        [out_pos(_B_IS_JALR), out_pos(_B_NEXT_PC_SEL1)],
        PortDirection.OUTPUT,
        signal_dir=Direction.SOUTH,
    )
    return m
