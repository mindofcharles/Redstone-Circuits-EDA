"""2-wide (col_pitch=2) immediate generator for RedCore-8 v2."""

from __future__ import annotations

from circuits.lib.sliced.shifter_perm import place_1x1_riser
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3


def build_cpu8_immgen() -> Module:
    """Extract ``imm8``, ``imm_i``, and ``imm_s`` plus pass-through ``inst[0..15]`` at ``col_pitch=2``.

    Inputs:
    - ``inst[0..15]`` at ``(2*i, 0, 0)``, ``signal_dir=SOUTH`` (plugs directly into ``sliced_latch(16)``).

    Outputs at ``z = 19`` (``signal_dir=SOUTH``):
    - ``inst_out[0..15]`` at ``(2*i, 0, 19)`` (bits ``0..7`` are also ``imm8``!)
    - ``imm8[0..7]`` at ``(2*i, 0, 19)``
    - ``imm_i[0..7]`` at ``(2*i, 4, 19)`` = ``[inst[0..5], inst[5], inst[5]]``
    - ``imm_s[0..7]`` at ``(2*i, 8, 19)`` = ``[inst[0..2], inst[9..11], inst[11], inst[11]]``
    """
    m = Module("cpu8_immgen_v2")
    z_out = 19

    # 1. Input repeaters + 1x1 risers for bits needed on y = 4 (0..5) and y = 8 (0..2, 9..11)
    need_y4 = {0, 1, 2, 3, 4, 5}
    need_y8 = {0, 1, 2, 9, 10, 11}
    inst_in: list[Vec3] = []
    inst_out: list[Vec3] = []

    for i in range(16):
        x = 2 * i
        inet = f"inst_{i}"
        inst_in.append(Vec3(x, 0, 0))
        inst_out.append(Vec3(x, 0, z_out))

        m.set_block((x, -1, 0), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, 0), Block.repeater(Direction.SOUTH, delay=1), net=inet)
        if i in need_y8:
            place_1x1_riser(m, x=x, z=1, y_bot=0, y_top=8, net=inet)
        elif i in need_y4:
            place_1x1_riser(m, x=x, z=1, y_bot=0, y_top=4, net=inet)
        else:
            m.set_block((x, -1, 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, 1), Block.dust(), net=inet)

        # Straight pass-through on y = 0 from z = 2 .. z_out (bits 0..7 double as imm8!)
        for zz in range(2, z_out + 1):
            m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
            if zz in (2, 12, z_out):
                m.set_block((x, 0, zz), Block.repeater(Direction.SOUTH, delay=1), net=inet)
            else:
                m.set_block((x, 0, zz), Block.dust(), net=inet)

    # 2. imm_i on y = 4: bits 0..5 straight South; bit 5 fans East at z = 16 -> x = 12, 14 (bits 6, 7)!
    imm_i_pos: list[Vec3] = []
    for i in range(6):
        x = 2 * i
        inet = f"inst_{i}"
        for zz in range(2, z_out + 1):
            m.set_block((x, 3, zz), Block.glass())
            if zz in (2, 12, z_out):
                m.set_block((x, 4, zz), Block.repeater(Direction.SOUTH, delay=1), net=inet)
            else:
                m.set_block((x, 4, zz), Block.dust(), net=inet)
        imm_i_pos.append(Vec3(x, 4, z_out))
    # Fan inst[5] from (10, 4, 16) East to (12, 4, 16) and (14, 4, 16) -> South to z_out
    for xx in (11, 12, 13, 14):
        m.set_block((xx, 3, 16), Block.glass())
        m.set_block((xx, 4, 16), Block.dust(), net="inst_5")
    for xd in (12, 14):
        for zz in (17, 18):
            m.set_block((xd, 3, zz), Block.glass())
            m.set_block((xd, 4, zz), Block.dust(), net="inst_5")
        m.set_block((xd, 3, z_out), Block.glass())
        m.set_block((xd, 4, z_out), Block.repeater(Direction.SOUTH, delay=1), net="inst_5")
        imm_i_pos.append(Vec3(xd, 4, z_out))

    # 3. imm_s on y = 8:
    #    - bits 0..2 straight South on y = 8 along x = 0, 2, 4!
    #    - bits 3, 4, 5 come from inst[9, 10, 11] (x = 18, 20, 22) shifted West on 3 tracks (z = 4, 7, 10)
    #      via y = 10 -> dropping to y = 8 at x = 6, 8, 10!
    #    - bits 6, 7 fan East from x = 10 (inst[11]) at z = 16 -> x = 12, 14!
    imm_s_pos: list[Vec3] = []
    for i in range(3):
        x = 2 * i
        inet = f"inst_{i}"
        for zz in range(2, z_out + 1):
            m.set_block((x, 7, zz), Block.glass())
            if zz in (2, 12, z_out):
                m.set_block((x, 8, zz), Block.repeater(Direction.SOUTH, delay=1), net=inet)
            else:
                m.set_block((x, 8, zz), Block.dust(), net=inet)
        imm_s_pos.append(Vec3(x, 8, z_out))

    for idx, (src_bit, dst_bit) in enumerate(((9, 3), (10, 4), (11, 5))):
        xs = 2 * src_bit  # 18, 20, 22
        xd = 2 * dst_bit  # 6, 8, 10
        zt = 6 + 3 * idx  # 6, 9, 12 (3-block Z pitch -> zero coupling!)
        snet = f"inst_{src_bit}"
        # Run South on y = 8 from z = 2 .. zt - 2, climb 8 -> 10 at zt - 1..zt, run West on y = 10 at zt!
        m.set_block((xs, 7, 2), Block.glass())
        m.set_block((xs, 8, 2), Block.repeater(Direction.SOUTH, delay=1), net=snet)
        for zz in range(3, zt - 1):
            m.set_block((xs, 7, zz), Block.glass())
            m.set_block((xs, 8, zz), Block.dust(), net=snet)
        m.set_block((xs, 8, zt - 1), Block.glass())
        m.set_block((xs, 9, zt - 1), Block.dust(), net=snet)
        m.set_block((xs, 9, zt), Block.glass())
        m.set_block((xs, 10, zt), Block.dust(), net=snet)

        # Horizontal West run on y = 10 at zt from xs - 1 down to xd (refresh right at xs - 1!)
        dist = 0
        for xx in range(xs - 1, xd - 1, -1):
            is_end = xx == xd
            m.set_block(
                (xx, 9, zt),
                Block.solid() if is_end else Block.glass(),
                net=snet if is_end else None,
                allow_shared_solid=True,
            )
            if xx == xs - 1 or (not is_end and dist >= 9 and (xx - xd) >= 1):
                m.set_block((xx, 10, zt), Block.repeater(Direction.WEST, delay=1), net=snet)
                dist = 0
            else:
                m.set_block((xx, 10, zt), Block.dust(), net=snet)
                dist += 1

        # Drop 10 -> 8 at xd over zt + 1 .. zt + 2, then straight South to z_out
        m.set_block((xd, 8, zt + 1), Block.solid(), net=snet, allow_shared_solid=True)
        m.set_block((xd, 9, zt + 1), Block.dust(), net=snet)
        for zz in range(zt + 2, z_out):
            m.set_block((xd, 7, zz), Block.glass())
            if zz == zt + 3:
                m.set_block((xd, 8, zz), Block.repeater(Direction.SOUTH, delay=1), net=snet)
            else:
                m.set_block((xd, 8, zz), Block.dust(), net=snet)
        m.set_block((xd, 7, z_out), Block.glass())
        m.set_block((xd, 8, z_out), Block.repeater(Direction.SOUTH, delay=1), net=snet)
        imm_s_pos.append(Vec3(xd, 8, z_out))

    # Fan inst[11] from (10, 8, 16) East to (12, 8, 16) and (14, 8, 16) -> South to z_out
    for xx in (11, 12, 13, 14):
        m.set_block((xx, 7, 16), Block.glass())
        m.set_block((xx, 8, 16), Block.dust(), net="inst_11")
    for xd in (12, 14):
        for zz in (17, 18):
            m.set_block((xd, 7, zz), Block.glass())
            m.set_block((xd, 8, zz), Block.dust(), net="inst_11")
        m.set_block((xd, 7, z_out), Block.glass())
        m.set_block((xd, 8, z_out), Block.repeater(Direction.SOUTH, delay=1), net="inst_11")
        imm_s_pos.append(Vec3(xd, 8, z_out))

    m.add_bus("inst", inst_in, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("inst_out", inst_out, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("imm8", inst_out[:8], PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("imm_i", imm_i_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("imm_s", imm_s_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


__all__ = ["build_cpu8_immgen"]
