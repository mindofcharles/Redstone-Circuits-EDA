"""South-end carry-out, signed overflow, SLT, and SLTU logic for the unified 3D ALU core."""

from __future__ import annotations

from rsceda.hdl.module import Module
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction


def wire_core_south_flags(
    m: Module,
    *,
    width: int,
    p: int,
    xor_unit: Module,
    not_unit: Module,
) -> tuple[int, int]:
    """Wire cout, signed overflow, SLT, and SLTU at the South end of the unified ALU core."""
    # --- H. cout, overflow, SLT = neg ^ ovf, SLTU = ~cout at South end (z >= W*p - 1) ---
    z_cout = width * p - 1
    m.set_block((22, 0, z_cout), Block.solid(), allow_shared_solid=True)
    m.set_block((22, 1, z_cout), Block.repeater(Direction.EAST, delay=1), net="cout_out")
    route_straight(m, (23, 1, z_cout), Direction.EAST, 33 - 23, net="cout_out")
    m.set_block((34, 0, z_cout), Block.solid(), allow_shared_solid=True)
    m.set_block((34, 1, z_cout), Block.repeater(Direction.EAST, delay=1), net="cout_out")
    m.allow_net_coupling(f"cin_{width}", "cout_out")

    # Overflow = cin_{W-1} XOR cout at (29, 0, z_ovf)
    z_ovf = width * p + 1
    m.place(xor_unit, at=(29, 0, z_ovf), name="ovf_xor")
    m.set_block((35, 0, z_ovf + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((35, 1, z_ovf + 1), Block.repeater(Direction.EAST, delay=1), net="ovf_out")
    m.allow_net_coupling("ovf_xor.out", "ovf_out")

    # Tap cout South at (27, 1, z_cout) -> ovf_xor.in_a (29, 1, z_ovf)
    m.set_block((27, 0, z_cout + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((27, 1, z_cout + 1), Block.repeater(Direction.SOUTH, delay=1), net="ovf_c")
    m.set_block((27, 0, z_ovf), Block.solid(), allow_shared_solid=True)
    m.set_block((27, 1, z_ovf), Block.dust(), net="ovf_c")
    m.set_block((28, 0, z_ovf), Block.solid(), allow_shared_solid=True)
    m.set_block((28, 1, z_ovf), Block.dust(), net="ovf_c")
    m.allow_net_coupling("cout_out", "ovf_c")
    m.allow_net_coupling("ovf_c", "ovf_xor.in_a")

    # Tap cin_{W-1} West via repeaters at x=20,19,18 -> 1x1 +4 torch tower at x=17 (clear of ghi_i
    # dust at x=16 and ghi_i tower at x=18!) -> 3-step glass climb to y=8 -> South along x=19, y=8 ->
    # descend East 7 steps (21..28) into ovf_xor.in_b (29, 1, z_ovf + 2)
    z_msb_cin = (width - 1) * p - 1
    for x in (20, 19, 18):
        m.set_block((x, 0, z_msb_cin), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 1, z_msb_cin), Block.repeater(Direction.WEST, delay=1), net="ovf_cin")
    m.allow_net_coupling(f"cin_{width - 1}", "ovf_cin")
    m.set_block((17, 1, z_msb_cin), Block.solid(), net="ovf_cin")
    for ys in (1, 3):
        m.set_block((17, ys + 1, z_msb_cin), Block.torch(Direction.DOWN), net="ovf_cin")
        m.set_block((17, ys + 2, z_msb_cin), Block.solid(), net="ovf_cin")
    m.set_block((16, 4, z_msb_cin), Block.glass())
    m.set_block((16, 5, z_msb_cin), Block.repeater(Direction.WEST, delay=1), net="ovf_cin")
    m.set_block((15, 4, z_msb_cin), Block.glass())
    m.set_block((15, 5, z_msb_cin), Block.dust(), net="ovf_cin")
    for dy, lx in ((5, 14), (6, 15)):
        m.set_block((lx, dy, z_msb_cin), Block.glass())
        m.set_block((lx, dy + 1, z_msb_cin), Block.dust(), net="ovf_cin")
    for x in (16, 17, 18, 19):
        m.set_block((x, 7, z_msb_cin), Block.glass())
        m.set_block((x, 8, z_msb_cin), Block.dust(), net="ovf_cin")
    m.set_block((19, 7, z_msb_cin + 1), Block.glass())
    m.set_block((19, 8, z_msb_cin + 1), Block.repeater(Direction.SOUTH, delay=1), net="ovf_cin")
    route_straight(
        m,
        (19, 8, z_msb_cin + 2),
        Direction.SOUTH,
        (z_ovf + 2) - (z_msb_cin + 2),
        support=Block.glass(),
        repeater_interval=10,
        net="ovf_cin",
    )
    m.set_block((20, 7, z_ovf + 2), Block.glass())
    m.set_block((20, 8, z_ovf + 2), Block.repeater(Direction.EAST, delay=1), net="ovf_cin")
    m.set_block((21, 7, z_ovf + 2), Block.solid(), net="ovf_cin")
    m.set_block((21, 8, z_ovf + 2), Block.dust(), net="ovf_cin")
    for step in range(1, 8):
        sx = 21 + step
        sy = 8 - step
        m.set_block((sx, sy - 1, z_ovf + 2), Block.solid(), net="ovf_cin", allow_shared_solid=True)
        m.set_block((sx, sy, z_ovf + 2), Block.dust(), net="ovf_cin")
    m.allow_net_coupling("ovf_cin", "ovf_xor.in_b")

    # SLTU = ~cout at (35..38, 0, z_cout), buffered at x=39, gated at x=40 by n_en_sltu (power 15)
    m.place(not_unit, at=(35, 0, z_cout), name="sltu_not")
    m.allow_net_coupling("cout_out", "sltu_not.in")
    m.set_block((39, 0, z_cout), Block.solid(), allow_shared_solid=True)
    m.set_block((39, 1, z_cout), Block.repeater(Direction.EAST, delay=1), net="sltu_pre")
    m.allow_net_coupling("sltu_not.out", "sltu_pre")
    m.set_block((40, 0, z_cout), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (40, 1, z_cout),
        Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
        net="sltu_gate",
    )
    m.allow_net_coupling("sltu_pre", "sltu_gate")
    m.allow_net_coupling("n_en_sltu", "sltu_gate")
    for x in (41, 42):
        m.set_block((x, 0, z_cout), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 1, z_cout), Block.repeater(Direction.EAST, delay=1), net="sltu_gate")
    for x in (43, 44):
        m.set_block((x, 0, z_cout), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 1, z_cout), Block.dust(), net="sltu_gate")
    m.set_block((45, 1, z_cout), Block.glass())
    m.set_block((45, 2, z_cout), Block.dust(), net="sltu_gate")
    m.set_block((46, 2, z_cout), Block.glass())
    m.set_block((46, 3, z_cout), Block.dust(), net="cmp_bit0")
    m.allow_net_coupling("sltu_gate", "cmp_bit0")

    # n_en_sltu spine along x = 41, y = 8 -> West on z_cout to x=36 -> South to z_cout + 1 ->
    # descend 6 steps East (36, 8) -> (42, 2, z_cout + 1) on SOLID(42, 1) ->
    # REPEATER(WEST) at (41, 1, z_cout + 1) -> DUST(power=15) at (40, 1, z_cout + 1)!
    m.set_block((41, 7, -3), Block.glass())
    m.set_block((41, 8, -3), Block.repeater(Direction.SOUTH, delay=1), net="n_en_sltu")
    r_sltu = route_straight(
        m,
        (41, 8, -2),
        Direction.SOUTH,
        z_cout - (-2),
        support=Block.glass(),
        repeater_interval=10,
        net="n_en_sltu",
    )
    if r_sltu.dust_since_refresh > 5:
        m.set_block(
            (41, 8, z_cout - 1),
            Block.repeater(Direction.SOUTH, delay=1),
            net="n_en_sltu",
            allow_overwrite=True,
        )
    m.set_block((40, 7, z_cout), Block.glass())
    m.set_block((40, 8, z_cout), Block.repeater(Direction.WEST, delay=1), net="n_en_sltu")
    for x in range(39, 35, -1):
        m.set_block((x, 7, z_cout), Block.glass())
        m.set_block((x, 8, z_cout), Block.dust(), net="n_en_sltu")
    m.set_block((36, 7, z_cout + 1), Block.solid(), net="n_en_sltu")
    m.set_block((36, 8, z_cout + 1), Block.dust(), net="n_en_sltu")
    for step in range(1, 7):
        sx = 36 + step
        sy = 8 - step
        m.set_block((sx, sy - 1, z_cout + 1), Block.solid(), net="n_en_sltu", allow_shared_solid=True)
        m.set_block((sx, sy, z_cout + 1), Block.dust(), net="n_en_sltu")
    m.set_block((42, 0, z_cout + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((41, 0, z_cout + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((41, 1, z_cout + 1), Block.repeater(Direction.WEST, delay=1), net="n_en_sltu")
    m.set_block((40, 0, z_cout + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((40, 1, z_cout + 1), Block.dust(), net="n_en_sltu")

    # SLT = neg XOR ovf at (37, 0, z_ovf + 1), buffered at (43, 1, z_ovf + 2), gated at (44, 1, z_ovf + 2)
    z_msb = (width - 1) * p
    # Tap neg = xor2_{W-1}.out from (34, 1, z_msb + 1) South-Up over cout_out (REPEATER at (34, 1, z_cout)!)
    m.set_block((34, 1, z_msb + 2), Block.glass())
    m.set_block((34, 2, z_msb + 2), Block.dust(), net="slt_neg")
    m.allow_net_coupling(f"xor2_{width - 1}.out", "slt_neg")
    m.set_block((34, 2, z_msb + 3), Block.glass())
    m.set_block((34, 3, z_msb + 3), Block.dust(), net="slt_neg")
    route_straight(
        m,
        (34, 3, z_msb + 4),
        Direction.SOUTH,
        (z_ovf + 3) - (z_msb + 4),
        support=Block.glass(),
        repeater_interval=8,
        dust_since_refresh=2,
        net="slt_neg",
    )
    m.set_block((34, 2, z_ovf + 3), Block.solid(), net="slt_neg", allow_overwrite=True)
    m.set_block((35, 0, z_ovf + 3), Block.solid(), allow_shared_solid=True)
    m.set_block((35, 1, z_ovf + 3), Block.solid(), net="slt_neg")
    m.set_block((35, 2, z_ovf + 3), Block.dust(), net="slt_neg")
    m.set_block((36, 0, z_ovf + 3), Block.solid(), allow_shared_solid=True)
    m.set_block((36, 1, z_ovf + 3), Block.dust(), net="slt_neg")

    m.set_block((36, 0, z_ovf + 1), Block.solid(), allow_shared_solid=True)
    m.set_block((36, 1, z_ovf + 1), Block.dust(), net="ovf_out")
    m.place(xor_unit, at=(37, 0, z_ovf + 1), name="slt_xor")
    m.allow_net_coupling("ovf_out", "slt_xor.in_a")
    m.allow_net_coupling("slt_neg", "slt_xor.in_b")

    m.set_block((43, 0, z_ovf + 2), Block.solid(), allow_shared_solid=True)
    m.set_block((43, 1, z_ovf + 2), Block.repeater(Direction.EAST, delay=1), net="slt_pre")
    m.allow_net_coupling("slt_xor.out", "slt_pre")
    m.set_block((44, 0, z_ovf + 2), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (44, 1, z_ovf + 2),
        Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
        net="slt_gate",
    )
    m.allow_net_coupling("slt_pre", "slt_gate")
    m.allow_net_coupling("n_en_slt", "slt_gate")
    m.set_block((45, 0, z_ovf + 2), Block.solid(), allow_shared_solid=True)
    m.set_block((45, 1, z_ovf + 2), Block.repeater(Direction.EAST, delay=1), net="slt_gate")
    m.set_block((46, 0, z_ovf + 2), Block.solid(), allow_shared_solid=True)
    m.set_block((46, 1, z_ovf + 2), Block.dust(), net="slt_gate")
    m.set_block((46, 1, z_ovf + 1), Block.glass())
    m.set_block((46, 2, z_ovf + 1), Block.dust(), net="slt_gate")
    m.set_block((46, 2, z_ovf), Block.glass())
    m.set_block((46, 3, z_ovf), Block.dust(), net="slt_gate")
    m.set_block((46, 2, z_cout + 1), Block.glass())
    m.set_block((46, 3, z_cout + 1), Block.dust(), net="cmp_bit0")
    m.allow_net_coupling("slt_gate", "cmp_bit0")

    # n_en_slt spine along x = 43, y = 8 from z = -3 to z_ovf + 5 -> West to x=37 -> North to z_ovf + 4 ->
    # descend 7 steps East (37, 8) -> (44, 1, z_ovf + 4) -> REPEATER(NORTH) at (44, 1, z_ovf + 3) [power 15!]
    m.set_block((43, 7, -3), Block.glass())
    m.set_block((43, 8, -3), Block.repeater(Direction.SOUTH, delay=1), net="n_en_slt")
    r_slt = route_straight(
        m,
        (43, 8, -2),
        Direction.SOUTH,
        (z_ovf + 5) - (-2),
        support=Block.glass(),
        repeater_interval=10,
        net="n_en_slt",
    )
    if r_slt.dust_since_refresh > 5:
        m.set_block(
            (43, 8, z_ovf + 4),
            Block.repeater(Direction.SOUTH, delay=1),
            net="n_en_slt",
            allow_overwrite=True,
        )
    m.set_block((42, 7, z_ovf + 5), Block.glass())
    m.set_block((42, 8, z_ovf + 5), Block.repeater(Direction.WEST, delay=1), net="n_en_slt")
    for x in range(41, 36, -1):
        m.set_block((x, 7, z_ovf + 5), Block.glass())
        m.set_block((x, 8, z_ovf + 5), Block.dust(), net="n_en_slt")
    m.set_block((37, 7, z_ovf + 4), Block.solid(), net="n_en_slt")
    m.set_block((37, 8, z_ovf + 4), Block.dust(), net="n_en_slt")
    for step in range(1, 8):
        sx = 37 + step
        sy = 8 - step
        m.set_block((sx, sy - 1, z_ovf + 4), Block.solid(), net="n_en_slt", allow_shared_solid=True)
        m.set_block((sx, sy, z_ovf + 4), Block.dust(), net="n_en_slt")
    m.set_block((44, 0, z_ovf + 3), Block.solid(), allow_shared_solid=True)
    m.set_block((44, 1, z_ovf + 3), Block.repeater(Direction.NORTH, delay=1), net="n_en_slt")

    # Route cmp_bit0 North along x = 46, y = 3 from z_cout - 1 to z = 0 -> (45, 1, -1) REPEATER(SOUTH) -> core_out_0!
    r_cmp = route_straight(
        m,
        (46, 3, z_cout - 1),
        Direction.NORTH,
        (z_cout - 1) - 0,
        support=Block.glass(),
        repeater_interval=10,
        dust_since_refresh=4,
        net="cmp_bit0",
    )
    if r_cmp.dust_since_refresh > 8:
        m.set_block(
            (46, 3, 1),
            Block.repeater(Direction.NORTH, delay=1),
            net="cmp_bit0",
            allow_overwrite=True,
        )
    m.set_block((46, 2, 0), Block.solid(), net="cmp_bit0", allow_overwrite=True)
    m.set_block((46, 0, -1), Block.solid(), allow_shared_solid=True)
    m.set_block((46, 1, -1), Block.solid(), net="cmp_bit0")
    m.set_block((46, 2, -1), Block.dust(), net="cmp_bit0")
    m.set_block((46, 0, -2), Block.solid(), allow_shared_solid=True)
    m.set_block((46, 1, -2), Block.dust(), net="cmp_bit0")
    m.set_block((45, 0, -2), Block.solid(), allow_shared_solid=True)
    m.set_block((45, 1, -2), Block.dust(), net="cmp_bit0")
    m.set_block((45, 0, -1), Block.solid(), allow_shared_solid=True)
    m.set_block((45, 1, -1), Block.repeater(Direction.SOUTH, delay=1), net="cmp_bit0")
    m.allow_net_coupling("cmp_bit0", "core_out_0")
    return z_cout, z_ovf
