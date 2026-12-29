"""2-wide (col_pitch=2) pure-binary bit-sliced ALU arithmetic/logic core and control decoder."""

from __future__ import annotations

from circuits.lib.sliced.adder import (
    place_3wide_xor_ha,
    place_carry_stage,
    place_input_align,
)
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _place_g_extract(m: Module, *, width: int, z_c: int, z_xor2: int, z_out: int) -> list[Vec3]:
    """Lift each bit's ``G[i] = A[i] & B_eff[i]`` from ``y=8`` to ``y=12`` and align onto ``(2*i, 4, z_out)``."""
    g_pos: list[Vec3] = []
    z_g_tw = z_c + 4  # 30
    z_tr0 = z_xor2 + 6  # 60 (even i shifts West -2 from 2*i+2 -> 2*i)
    z_tr1 = z_xor2 + 9  # 63 (odd i shifts West -2 from 2*i+2 -> 2*i)

    for i in range(width):
        x = 2 * i
        g_net = f"ha{i}_g"

        # 1. Lift G[i] from (2*i+3, 8, z_g_tw/z_c+2) -> (2*i+2, 12, z_lift+1) staggered by parity!
        if i % 2 == 0:
            # Even i: SOLID(x+3, 8, 30) -> REP(S)(31) -> DUST(x+3, 32) -> DUST(x+2, 32) -> REP(S)(x+2, 33) -> tower at z=34
            m.set_block((x + 3, 7, z_g_tw + 1), Block.glass())
            m.set_block((x + 3, 8, z_g_tw + 1), Block.repeater(Direction.SOUTH, delay=1), net=g_net)
            for xx in (x + 3, x + 2):
                m.set_block((xx, 7, z_g_tw + 2), Block.glass())
                m.set_block((xx, 8, z_g_tw + 2), Block.dust(), net=g_net)
            m.set_block((x + 2, 7, z_g_tw + 3), Block.glass())
            m.set_block((x + 2, 8, z_g_tw + 3), Block.repeater(Direction.SOUTH, delay=1), net=g_net)
            z_lift = z_g_tw + 4  # 34
        else:
            # Odd i: DUST(x+3, 8, 28) -> REP(S)(29..34) -> DUST(x+3, 35) -> DUST(x+2, 35) -> REP(S)(x+2, 36) -> tower at z=37
            for zz in range(z_c + 3, z_g_tw + 5):
                m.set_block((x + 3, 7, zz), Block.glass())
                m.set_block((x + 3, 8, zz), Block.repeater(Direction.SOUTH, delay=1), net=g_net)
            for xx in (x + 3, x + 2):
                m.set_block((xx, 7, z_g_tw + 5), Block.glass())
                m.set_block((xx, 8, z_g_tw + 5), Block.dust(), net=g_net)
            m.set_block((x + 2, 7, z_g_tw + 6), Block.glass())
            m.set_block((x + 2, 8, z_g_tw + 6), Block.repeater(Direction.SOUTH, delay=1), net=g_net)
            z_lift = z_g_tw + 7  # 37

        # 1x1 non-inverting torch tower y = 8 -> 12 at (x + 2, 8..12, z_lift)
        m.set_block((x + 2, 8, z_lift), Block.solid(), net=g_net)
        for yt in (9, 11):
            m.set_block((x + 2, yt, z_lift), Block.torch(Direction.DOWN), net=g_net)
            m.set_block((x + 2, yt + 1, z_lift), Block.solid(), net=g_net)

        # 2. Run South on (x + 2, 12, z_lift + 1 .. zt - 2), drop to y = 10 at zt, shift West -2 -> (x, 10, zt)
        zt = z_tr0 if (i % 2 == 0) else z_tr1
        m.set_block((x + 2, 11, z_lift + 1), Block.glass())
        m.set_block((x + 2, 12, z_lift + 1), Block.repeater(Direction.SOUTH, delay=1), net=g_net)
        dist = 0
        for zz in range(z_lift + 2, zt - 1):
            is_drop = zz == zt - 2
            m.set_block(
                (x + 2, 11, zz),
                Block.solid() if is_drop else Block.glass(),
                net=g_net if is_drop else None,
                allow_shared_solid=True,
            )
            if not is_drop and dist >= 10 and zz < zt - 3:
                m.set_block((x + 2, 12, zz), Block.repeater(Direction.SOUTH, delay=1), net=g_net)
                dist = 0
            else:
                m.set_block((x + 2, 12, zz), Block.dust(), net=g_net)
                dist += 1
        m.set_block((x + 2, 10, zt - 1), Block.solid(), net=g_net, allow_shared_solid=True)
        m.set_block((x + 2, 11, zt - 1), Block.dust(), net=g_net)

        # Horizontal West -2 shift on y = 10 at zt: (x+2) -> (x+1) -> (x)
        m.set_block((x + 2, 9, zt), Block.glass())
        m.set_block((x + 2, 10, zt), Block.dust(), net=g_net)
        m.set_block((x + 1, 9, zt), Block.glass())
        m.set_block((x + 1, 10, zt), Block.repeater(Direction.WEST, delay=1), net=g_net)
        m.set_block((x, 9, zt), Block.solid(), net=g_net, allow_shared_solid=True)
        m.set_block((x, 10, zt), Block.dust(), net=g_net)

        # 3. Drop 10 -> 4 over 6 blocks South along x, exit REPEATER(SOUTH) at (x, 4, z_out)
        for s in range(6):
            sy = 9 - s
            sz = (zt + 1) + s
            m.set_block((x, sy - 1, sz), Block.solid(), net=g_net, allow_shared_solid=True)
            m.set_block((x, sy, sz), Block.dust(), net=g_net)
        for zz in range(zt + 7, z_out):
            m.set_block((x, 3, zz), Block.glass())
            m.set_block((x, 4, zz), Block.dust(), net=g_net)
        m.set_block((x, 3, z_out), Block.glass())
        m.set_block((x, 4, z_out), Block.repeater(Direction.SOUTH, delay=1), net=g_net)
        g_pos.append(Vec3(x, 4, z_out))

    return g_pos


def build_sliced_alu_core(width: int) -> Module:
    """Build the 2-wide bit-sliced arithmetic/logic core computing ``sum``, ``g``, and MSB carry/P taps.

    - ``a`` inputs: ``(2*i, 4, 0)``, ``signal_dir=SOUTH``
    - ``b`` inputs: ``(2*i, 0, 0)``, ``signal_dir=SOUTH`` (caller applies ``^ is_sub``)
    - ``cin`` input: ``(-1, 8, 26)``, ``signal_dir=EAST``
    - ``en_carry`` input: ``(-1, 7, 40)``, ``signal_dir=EAST``
    - ``sum`` outputs: ``(2*i, 0, 71)``, ``signal_dir=SOUTH`` (``P ^ (carry & en_carry)``)
    - ``g`` outputs: ``(2*i, 4, 71)``, ``signal_dir=SOUTH`` (``A & B_eff``)
    - ``cout`` output: ``(2*width + 2, 8, 26)``, ``signal_dir=EAST``
    - ``p_msb`` output: ``(2*width + 2, 4, 25)``, ``signal_dir=EAST`` (for ``SLT = p_msb ^ cout``)
    - ``c_msb`` output: ``(2*width + 2, 10, 27)``, ``signal_dir=EAST`` (for ``overflow = c_msb ^ cout``)
    """
    if width < 2 or (width % 2) != 0:
        raise ValueError("width must be an even integer >= 2")

    m = Module(f"sliced_alu_core_{width}")
    z_ha = 10
    z_c = 26

    a_pos: list[Vec3] = []
    b_pos: list[Vec3] = []
    for i in range(width):
        x = 2 * i
        anet = f"a_{i}"
        bnet = f"b_{i}"
        a_pos.append(Vec3(x, 4, 0))
        b_pos.append(Vec3(x, 0, 0))
        place_input_align(m, i=i, anet=anet, bnet=bnet)
        y_f = 4 if (i % 2 == 1) else 0
        place_3wide_xor_ha(
            m, x=x, y_f=y_f, z0=z_ha, a_net=anet, b_net=bnet, prefix=f"ha{i}", with_and_nxor=True
        )

    z_xor2, cin_pos, cout_pos = place_carry_stage(
        m, width=width, z_ha=z_ha, ha_prefix="ha", enable_carry_rail=True
    )
    z_out = z_xor2 + 17  # 71

    sum_pos: list[Vec3] = []
    for i in range(width):
        x = 2 * i
        y_f = 4 if (i % 2 == 1) else 0
        s_net = f"sum{i}_p"
        xor2 = place_3wide_xor_ha(
            m,
            x=x,
            y_f=y_f,
            z0=z_xor2,
            a_net=f"ha{i}_p",
            b_net=f"cg_{i}",
            prefix=f"sum{i}",
            with_and_nxor=False,
        )
        z_x2_out = xor2["xor"].z  # 63
        if y_f == 0:
            for zz in range(z_x2_out + 1, z_out):
                m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
                m.set_block((x, 0, zz), Block.dust(), net=s_net)
        else:
            for s in range(4):
                sy = 4 - s
                sz = (z_x2_out + 1) + s
                m.set_block((x, sy - 1, sz), Block.solid(), net=s_net, allow_shared_solid=True)
                m.set_block((x, sy, sz), Block.dust(), net=s_net)
            for zz in range(z_x2_out + 5, z_out):
                m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
                m.set_block((x, 0, zz), Block.dust(), net=s_net)
        m.set_block((x, -1, z_out), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_out), Block.repeater(Direction.SOUTH, delay=1), net=s_net)
        sum_pos.append(Vec3(x, 0, z_out))

    g_pos = _place_g_extract(m, width=width, z_c=z_c, z_xor2=z_xor2, z_out=z_out)

    # Export p_msb = ha{width-1}_p from (2*width - 1, 4, 25) East -> (2*width + 2, 4, 25)
    p_msb_net = f"ha{width - 1}_p"
    for xx in (2 * width, 2 * width + 1, 2 * width + 2):
        m.set_block((xx, 3, 25), Block.glass())
        if xx in (2 * width, 2 * width + 2):
            m.set_block((xx, 4, 25), Block.repeater(Direction.EAST, delay=1), net=p_msb_net)
        else:
            m.set_block((xx, 4, 25), Block.dust(), net=p_msb_net)

    # Export c_msb = c_{width-1} from (2*width - 1, 10, 27) East -> (2*width + 2, 10, 27)
    c_msb_net = f"c_{width - 1}"
    for xx in (2 * width, 2 * width + 1, 2 * width + 2):
        m.set_block((xx, 9, 27), Block.glass())
        if xx in (2 * width, 2 * width + 2):
            m.set_block((xx, 10, 27), Block.repeater(Direction.EAST, delay=1), net=c_msb_net)
        else:
            m.set_block((xx, 10, 27), Block.dust(), net=c_msb_net)

    m.add_bus("a", a_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("b", b_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("cin", cin_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("en_carry", (-1, 7, z_c + 14), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("sum", sum_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("g", g_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("cout", cout_pos, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("p_msb", (2 * width + 2, 4, 25), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    m.add_port("c_msb", (2 * width + 2, 10, 27), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_sliced_alu_ctrl() -> Module:
    """Build a compact 4-bit RV32I ALU opcode decoder (``op[0..3]`` -> 9 control signals).

    Inputs: ``op[0..3]`` at ``(0, 0, 3*k)`` (``k = 0..3``), ``signal_dir=EAST``.
    Outputs (all ``signal_dir=EAST`` on ``y = 7`` at ``x = 30``):
    - ``is_sub``   at ``(30, 7, 15)``: ``b3 | (~b2 & b1)``
    - ``en_carry`` at ``(30, 7, 18)``: ``~b2``
    - ``en_s``     at ``(30, 7, 21)``: ``~b0 & ~(~b2 & b1)``
    - ``en_g``     at ``(30, 7, 24)``: ``b2 & b1``
    - ``en_shift`` at ``(30, 7, 27)``: ``b0 & ~b1``
    - ``en_slt``   at ``(30, 7, 30)``: ``(~b2 & b1) & ~b0``
    - ``en_sltu``  at ``(30, 7, 33)``: ``(~b2 & b1) & b0``
    - ``sh_right`` at ``(30, 7, 36)``: ``b2``
    - ``sh_arith`` at ``(30, 7, 39)``: ``b3``
    """
    m = Module("sliced_alu_ctrl")
    col_x = {"b0": 3, "nb0": 6, "b1": 9, "nb1": 12, "b2": 15, "nb2": 18, "b3": 21, "is_cmp": 24}
    op_pos: list[Vec3] = []

    for k in range(4):
        zk = 3 * k
        op_pos.append(Vec3(0, 0, zk))
        bnet = f"b{k}"
        nbnet = f"nb{k}"
        xc = col_x[bnet]
        m.set_block((0, -1, zk), Block.solid(), allow_shared_solid=True)
        m.set_block((0, 0, zk), Block.repeater(Direction.EAST, delay=1), net=bnet)
        dist = 0
        for xx in range(1, xc):
            m.set_block((xx, -1, zk), Block.solid(), allow_shared_solid=True)
            if xx == xc - 1 or (dist >= 9 and xx < xc - 2):
                m.set_block((xx, 0, zk), Block.repeater(Direction.EAST, delay=1), net=bnet)
                dist = 0
            else:
                m.set_block((xx, 0, zk), Block.dust(), net=bnet)
                dist += 1
        m.set_block((xc, 0, zk), Block.solid(), net=bnet)
        for yt in (1, 3):
            m.set_block((xc, yt, zk), Block.torch(Direction.DOWN), net=bnet)
            m.set_block((xc, yt + 1, zk), Block.solid(), net=bnet)
        if k < 3:
            xnc = col_x[nbnet]
            m.allow_net_coupling(bnet, nbnet)
            m.set_block((xc, -1, zk + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((xc, 0, zk + 1), Block.torch(Direction.NORTH), net=nbnet)
            m.set_block((xc + 1, -1, zk + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((xc + 1, 0, zk + 1), Block.dust(), net=nbnet)
            m.set_block((xc + 2, -1, zk + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((xc + 2, 0, zk + 1), Block.repeater(Direction.EAST, delay=1), net=nbnet)
            m.set_block((xnc, 0, zk + 1), Block.solid(), net=nbnet)
            for yt in (1, 3):
                m.set_block((xnc, yt, zk + 1), Block.torch(Direction.DOWN), net=nbnet)
                m.set_block((xnc, yt + 1, zk + 1), Block.solid(), net=nbnet)

    row_specs: list[tuple[str, int, list[str], bool]] = [
        ("is_cmp", 12, ["b2", "nb1"], True),
        ("is_sub", 15, ["b3", "is_cmp"], False),
        ("en_carry", 18, ["nb2"], False),
        ("en_s", 21, ["b0", "is_cmp"], True),
        ("en_g", 24, ["nb2", "nb1"], True),
        ("en_shift", 27, ["nb0", "b1"], True),
        ("en_slt", 30, ["b2", "nb1", "b0"], True),
        ("en_sltu", 33, ["b2", "nb1", "nb0"], True),
        ("sh_right", 36, ["b2"], False),
        ("sh_arith", 39, ["b3"], False),
    ]

    src_z = {"b0": 0, "nb0": 1, "b1": 3, "nb1": 4, "b2": 6, "nb2": 7, "b3": 9, "is_cmp": 12}
    col_taps: dict[str, set[int]] = {c: set() for c in col_x}
    for _, zr, cols, _ in row_specs:
        for c in cols:
            col_taps[c].add(zr)

    for cname, xc in col_x.items():
        if not col_taps[cname]:
            continue
        z_start = src_z[cname]
        z_max = max(col_taps[cname])
        dist = 0
        for zz in range(z_start + 1, z_max + 1):
            m.set_block((xc, 3, zz), Block.glass())
            if zz not in col_taps[cname] and dist >= 4 and zz < z_max:
                m.set_block((xc, 4, zz), Block.repeater(Direction.SOUTH, delay=1), net=cname)
                dist = 0
            else:
                m.set_block((xc, 4, zz), Block.dust(), net=cname)
                dist += 1

    x_out_pin = 30
    out_ports: dict[str, Vec3] = {}
    for rname, zr, cols, invert in row_specs:
        r_or = f"{rname}_or"
        xs = [col_x[c] + 1 for c in cols]
        x_min = min(xs)
        x_end = 19 if rname == "is_cmp" else 26

        for c in cols:
            xc = col_x[c]
            m.allow_net_coupling(c, r_or)
            m.set_block((xc + 1, 4, zr), Block.glass())
            m.set_block((xc + 1, 5, zr), Block.dust(), net=c)
            m.set_block((xc + 1, 5, zr + 1), Block.glass())
            m.set_block((xc + 1, 6, zr + 1), Block.dust(), net=c)
            m.set_block((xc + 1, 6, zr), Block.glass())
            m.set_block((xc + 1, 7, zr), Block.dust(), net=r_or)

        tap_set = set(xs)
        dist = 0
        for xx in range(x_min, x_end + 1):
            if xx in tap_set:
                dist += 1
                continue
            m.set_block((xx, 6, zr), Block.glass())
            if dist >= 4 and xx < x_end and (xx + 1) not in tap_set:
                m.set_block((xx, 7, zr), Block.repeater(Direction.EAST, delay=1), net=r_or)
                dist = 0
            else:
                m.set_block((xx, 7, zr), Block.dust(), net=r_or)
                dist += 1

        if rname == "is_cmp":
            # Invert is_cmp = ~(b2 | nb1) at x=21 -> drop 7->4 going North-East onto column (24, 4, 12)!
            m.allow_net_coupling(r_or, "is_cmp")
            m.set_block((20, 6, zr), Block.glass())
            m.set_block((20, 7, zr), Block.repeater(Direction.EAST, delay=1), net=r_or)
            m.set_block((21, 7, zr), Block.solid(), net=r_or)
            m.set_block((22, 6, zr), Block.glass())
            m.set_block((22, 7, zr), Block.torch(Direction.WEST), net="is_cmp")
            # Drop 7 -> 4 via (23, 7, 12) -> (23, 6, 11) -> (23, 5, 10) -> (23, 4, 9) -> (24, 4, 9..12)
            for s in range(3):
                m.set_block((23, 6 - s, zr - s), Block.solid(), net="is_cmp", allow_shared_solid=True)
                m.set_block((23, 7 - s, zr - s), Block.dust(), net="is_cmp")
            m.set_block((23, 3, zr - 3), Block.glass())
            m.set_block((23, 4, zr - 3), Block.dust(), net="is_cmp")
            for zz in range(zr - 3, zr + 1):
                m.set_block((24, 3, zz), Block.glass())
                m.set_block((24, 4, zz), Block.dust(), net="is_cmp")
        else:
            m.allow_net_coupling(r_or, rname)
            m.set_block((27, 6, zr), Block.glass())
            m.set_block((27, 7, zr), Block.repeater(Direction.EAST, delay=1), net=r_or)
            if invert:
                m.set_block((28, 7, zr), Block.solid(), net=r_or)
                m.set_block((29, 6, zr), Block.glass())
                m.set_block((29, 7, zr), Block.torch(Direction.WEST), net=rname)
            else:
                for xx in (28, 29):
                    m.set_block((xx, 6, zr), Block.glass())
                    m.set_block((xx, 7, zr), Block.dust(), net=rname)
            m.set_block((x_out_pin, 6, zr), Block.glass())
            m.set_block((x_out_pin, 7, zr), Block.repeater(Direction.EAST, delay=1), net=rname)
            out_ports[rname] = Vec3(x_out_pin, 7, zr)

    m.add_bus("op", op_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    for rname, pos in out_ports.items():
        m.add_port(rname, pos, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


__all__ = ["build_sliced_alu_core", "build_sliced_alu_ctrl"]
