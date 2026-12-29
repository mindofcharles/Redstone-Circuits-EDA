"""2-wide (col_pitch=2) pure-binary bit-sliced barrel shifter supporting SLL, SRL, and SRA."""

from __future__ import annotations

from circuits.lib.sliced.mux import place_2wide_gate_rail
from circuits.lib.sliced.shifter_perm import place_1x1_riser, place_shift_perm
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _place_stage_west_ctrl(
    m: Module,
    *,
    k: int,
    z_mux: int,
    is_right_net: str,
    nright_net: str,
) -> Vec3:
    """Build West stage control generating ``~shamt[k]``, ``en_left``, and ``en_right``."""
    sh_in = f"shamt_{k}"
    nsh_net = f"st{k}_nsh"
    enl_net = f"st{k}_enl"
    enr_net = f"st{k}_enr"
    m.allow_net_coupling(sh_in, nsh_net)
    m.allow_net_coupling(sh_in, enl_net)
    m.allow_net_coupling(is_right_net, enl_net)
    m.allow_net_coupling(sh_in, enr_net)
    m.allow_net_coupling(nright_net, enr_net)

    for xx in range(-13, -4):
        m.set_block((xx, 1, z_mux + 1), Block.glass())
        if xx in (-13, -6):
            m.set_block((xx, 2, z_mux + 1), Block.repeater(Direction.EAST, delay=1), net=sh_in)
        else:
            m.set_block((xx, 2, z_mux + 1), Block.dust(), net=sh_in)

    # (a) ~shamt[k] -> (-1, -3, z_mux + 1)
    m.set_block((-4, 2, z_mux + 1), Block.target(), net=sh_in)
    m.set_block((-3, 1, z_mux + 1), Block.glass())
    m.set_block((-3, 2, z_mux + 1), Block.torch(Direction.WEST), net=nsh_net)
    m.set_block((-3, 1, z_mux), Block.solid(), net=nsh_net, allow_shared_solid=True)
    m.set_block((-3, 2, z_mux), Block.dust(), net=nsh_net)
    for s in range(5):
        sy = 1 - s
        sz = (z_mux - 1) - s
        m.set_block((-3, sy - 1, sz), Block.solid(), net=nsh_net, allow_shared_solid=True)
        m.set_block((-3, sy, sz), Block.dust(), net=nsh_net)
    z_bot_turn = z_mux - 5
    m.set_block((-2, -4, z_bot_turn), Block.solid(), allow_shared_solid=True)
    m.set_block((-2, -3, z_bot_turn), Block.dust(), net=nsh_net)
    for zz in range(z_bot_turn + 1, z_mux + 2):
        m.set_block((-2, -4, zz), Block.solid(), allow_shared_solid=True)
        m.set_block((-2, -3, zz), Block.dust(), net=nsh_net)

    # (b) en_left = shamt & ~is_right -> (-1, 2, z_mux + 3)
    for zz in (z_mux + 2, z_mux + 3):
        m.set_block((-5, 1, zz), Block.glass())
        m.set_block((-5, 2, zz), Block.dust(), net=sh_in)
    m.set_block((-4, 1, z_mux + 3), Block.glass())
    m.set_block((-4, 2, z_mux + 3), Block.repeater(Direction.EAST, delay=1), net=sh_in)
    m.set_block((-3, 1, z_mux + 3), Block.glass())
    m.set_block(
        (-3, 2, z_mux + 3),
        Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
        net=enl_net,
    )
    m.set_block((-2, 1, z_mux + 3), Block.glass())
    m.set_block((-2, 2, z_mux + 3), Block.repeater(Direction.EAST, delay=1), net=enl_net)
    m.set_block((-6, -1, z_mux + 5), Block.solid(), allow_shared_solid=True)
    m.set_block((-6, 0, z_mux + 5), Block.repeater(Direction.EAST, delay=1), net=is_right_net)
    m.set_block((-5, -1, z_mux + 5), Block.solid(), allow_shared_solid=True)
    m.set_block((-5, 0, z_mux + 5), Block.dust(), net=is_right_net)
    m.set_block((-4, 0, z_mux + 5), Block.glass())
    m.set_block((-4, 1, z_mux + 5), Block.dust(), net=is_right_net)
    m.set_block((-3, 1, z_mux + 5), Block.glass())
    m.set_block((-3, 2, z_mux + 5), Block.dust(), net=is_right_net)
    m.set_block((-3, 1, z_mux + 4), Block.glass())
    m.set_block((-3, 2, z_mux + 4), Block.repeater(Direction.NORTH, delay=1), net=is_right_net)

    # (c) en_right = shamt & is_right -> (-1, 10, z_mux + 3)
    m.set_block((-5, 1, z_mux + 4), Block.glass())
    m.set_block((-5, 2, z_mux + 4), Block.repeater(Direction.SOUTH, delay=1), net=sh_in)
    place_1x1_riser(m, x=-5, z=z_mux + 5, y_bot=2, y_top=10, net=sh_in)
    m.set_block((-5, 9, z_mux + 4), Block.glass())
    m.set_block((-5, 10, z_mux + 4), Block.repeater(Direction.NORTH, delay=1), net=sh_in)
    m.set_block((-5, 9, z_mux + 3), Block.glass())
    m.set_block((-5, 10, z_mux + 3), Block.dust(), net=sh_in)
    m.set_block((-4, 9, z_mux + 3), Block.glass())
    m.set_block((-4, 10, z_mux + 3), Block.repeater(Direction.EAST, delay=1), net=sh_in)
    m.set_block((-3, 9, z_mux + 3), Block.glass())
    m.set_block(
        (-3, 10, z_mux + 3),
        Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
        net=enr_net,
    )
    m.set_block((-2, 9, z_mux + 3), Block.glass())
    m.set_block((-2, 10, z_mux + 3), Block.repeater(Direction.EAST, delay=1), net=enr_net)
    m.set_block((-10, -1, z_mux + 7), Block.solid(), allow_shared_solid=True)
    m.set_block((-10, 0, z_mux + 7), Block.repeater(Direction.EAST, delay=1), net=nright_net)
    place_1x1_riser(m, x=-9, z=z_mux + 7, y_bot=0, y_top=8, net=nright_net)
    m.set_block((-8, 7, z_mux + 7), Block.glass())
    m.set_block((-8, 8, z_mux + 7), Block.repeater(Direction.EAST, delay=1), net=nright_net)
    for xx in (-7, -6, -5):
        m.set_block((xx, 7, z_mux + 7), Block.glass())
        m.set_block((xx, 8, z_mux + 7), Block.dust(), net=nright_net)
    m.set_block((-4, 8, z_mux + 7), Block.glass())
    m.set_block((-4, 9, z_mux + 7), Block.dust(), net=nright_net)
    m.set_block((-3, 9, z_mux + 7), Block.glass())
    m.set_block((-3, 10, z_mux + 7), Block.dust(), net=nright_net)
    for zz in (z_mux + 6, z_mux + 5):
        m.set_block((-3, 9, zz), Block.glass())
        m.set_block((-3, 10, zz), Block.dust(), net=nright_net)
    m.set_block((-3, 9, z_mux + 4), Block.glass())
    m.set_block((-3, 10, z_mux + 4), Block.repeater(Direction.NORTH, delay=1), net=nright_net)

    return Vec3(-13, 2, z_mux + 1)


def build_sliced_shifter(width: int) -> Module:
    """Build a 2-wide (col_pitch=2) pure-binary barrel shifter supporting SLL, SRL, and SRA.

    - ``a`` inputs: ``(2*i, 0, 0)``, ``signal_dir=SOUTH``
    - ``shamt`` inputs: West side, ``log2(width)`` bits, ``signal_dir=EAST``
    - ``is_right`` input: West side at ``(-7, 0, 0)``, ``signal_dir=SOUTH`` (``0=SLL, 1=SRL/SRA``)
    - ``is_arith`` input: East side at ``(2*width + 6, 14, 0)``, ``signal_dir=WEST`` (``0=logical, 1=SRA``)
    - ``y`` outputs: ``(2*i, 0, z_out)``, ``signal_dir=SOUTH``
    """
    if width < 2 or (width & (width - 1)) != 0:
        raise ValueError("width must be a power of two >= 2")

    n_stages = width.bit_length() - 1
    m = Module(f"sliced_shifter_{width}")

    x_narith = 2 * width + 4
    narith_net = "narith_spine"
    m.allow_net_coupling("is_arith_in", narith_net)

    is_right_net = "is_right_spine"
    nright_net = "nright_spine"
    m.allow_net_coupling(is_right_net, nright_net)

    a_pos = [Vec3(2 * i, 0, 0) for i in range(width)]
    shamt_pos: list[Vec3] = []
    stage_mux_zs: list[int] = []
    stage_fill_zs: list[int] = []

    z_cur = 0
    for k in range(n_stages):
        shift = 1 << k
        in_pref = "a" if k == 0 else f"st{k - 1}_y"
        out_pref = f"st{k}_y"
        z_tw = z_cur + 1
        z_perm0 = z_tw + 2

        for i in range(width):
            x = 2 * i
            inet = f"{in_pref}_{i}"
            m.set_block((x, -1, z_cur), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, z_cur), Block.repeater(Direction.SOUTH, delay=1), net=inet)
            place_1x1_riser(m, x=x, z=z_tw, y_bot=0, y_top=16, net=inet)
            m.set_block((x, -1, z_tw + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, z_tw + 1), Block.repeater(Direction.SOUTH, delay=1), net=inet)
            m.set_block((x, 7, z_tw + 1), Block.glass())
            m.set_block((x, 8, z_tw + 1), Block.repeater(Direction.SOUTH, delay=1), net=inet)
            m.set_block((x, 15, z_tw + 1), Block.glass())
            m.set_block((x, 16, z_tw + 1), Block.repeater(Direction.SOUTH, delay=1), net=inet)

        z_end_l = place_shift_perm(
            m,
            width=width,
            shift=shift,
            y_base=4,
            z0=z_perm0,
            is_right=False,
            prefix=f"st{k}L",
            in_net_fn=lambda idx, p=in_pref: f"{p}_{idx}",
            out_net_fn=lambda idx, p=out_pref: f"{p}_{idx}",
        )
        z_end_r = place_shift_perm(
            m,
            width=width,
            shift=shift,
            y_base=12,
            z0=z_perm0,
            is_right=True,
            prefix=f"st{k}R",
            in_net_fn=lambda idx, p=in_pref: f"{p}_{idx}",
            out_net_fn=lambda idx, p=out_pref: f"{p}_{idx}",
            narith_net=narith_net,
            narith_src_x=x_narith,
        )
        assert z_end_l == z_end_r
        z_mux = z_end_l + 1
        stage_mux_zs.append(z_mux)
        stage_fill_zs.append(z_end_l - 3)

        for i in range(width):
            x = 2 * i
            inet = f"{in_pref}_{i}"
            dist = 0
            for zz in range(z_tw + 2, z_mux + 2):
                m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
                if dist >= 11 or zz == z_mux + 1:
                    m.set_block((x, 0, zz), Block.repeater(Direction.SOUTH, delay=1), net=inet)
                    dist = 0
                else:
                    m.set_block((x, 0, zz), Block.dust(), net=inet)
                    dist += 1

        place_2wide_gate_rail(
            m, width=width, y_gate=0, z_gate=z_mux + 2, x_start=-1, rail_net=f"st{k}_nsh", gate_net=f"st{k}_sh_g"
        )
        place_2wide_gate_rail(
            m, width=width, y_gate=5, z_gate=z_mux + 4, x_start=-1, rail_net=f"st{k}_enl", gate_net=f"st{k}_nenl_g"
        )
        place_2wide_gate_rail(
            m, width=width, y_gate=13, z_gate=z_mux + 4, x_start=-1, rail_net=f"st{k}_enr", gate_net=f"st{k}_nenr_g"
        )

        shamt_pos.append(
            _place_stage_west_ctrl(m, k=k, z_mux=z_mux, is_right_net=is_right_net, nright_net=nright_net)
        )

        for i in range(width):
            x = 2 * i
            inet = f"{in_pref}_{i}"
            ynet = f"{out_pref}_{i}"
            m.allow_net_coupling(inet, ynet)
            m.allow_net_coupling(f"st{k}_sh_g", ynet)
            m.allow_net_coupling(f"st{k}_nenl_g", ynet)
            m.allow_net_coupling(f"st{k}_nenr_g", ynet)

            m.set_block((x, -1, z_mux + 2), Block.glass())
            m.set_block((x, 0, z_mux + 2), Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT), net=ynet)
            m.set_block((x, -1, z_mux + 3), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, z_mux + 3), Block.repeater(Direction.SOUTH, delay=1), net=ynet)
            for zz in range(z_mux + 4, z_mux + 8):
                m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
                m.set_block((x, 0, zz), Block.dust(), net=ynet)
            m.set_block((x, -1, z_mux + 8), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, z_mux + 8), Block.repeater(Direction.SOUTH, delay=1), net=ynet)
            for zz in range(z_mux + 10, z_mux + 16):
                m.set_block((x, -1, zz), Block.solid(), allow_shared_solid=True)
                m.set_block((x, 0, zz), Block.dust(), net=ynet)
            m.set_block((x, -1, z_mux + 16), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, z_mux + 16), Block.repeater(Direction.SOUTH, delay=1), net=ynet)
            m.set_block((x, -1, z_mux + 18), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, z_mux + 18), Block.dust(), net=ynet)

            if i >= shift:
                lnet = f"st{k}L_s{i - shift}"
                m.allow_net_coupling(lnet, ynet)
                for zz in (z_mux, z_mux + 1):
                    m.set_block((x, 3, zz), Block.glass())
                    m.set_block((x, 4, zz), Block.dust(), net=lnet)
                m.set_block((x, 4, z_mux + 2), Block.glass())
                m.set_block((x, 5, z_mux + 2), Block.dust(), net=lnet)
                m.set_block((x, 4, z_mux + 3), Block.glass())
                m.set_block((x, 5, z_mux + 3), Block.repeater(Direction.SOUTH, delay=1), net=lnet)
                m.set_block((x, 4, z_mux + 4), Block.glass())
                m.set_block((x, 5, z_mux + 4), Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT), net=ynet)
                for s in range(5):
                    m.set_block((x, 4 - s, z_mux + 5 + s), Block.solid(), net=ynet, allow_shared_solid=True)
                    m.set_block((x, 5 - s, z_mux + 5 + s), Block.dust(), net=ynet)
            else:
                m.set_block((x, 0, z_mux + 9), Block.solid(), net=ynet, allow_shared_solid=True)

            rnet = f"st{k}R_s{i + shift}" if i + shift < width else f"st{k}R_fill"
            m.allow_net_coupling(rnet, ynet)
            for zz in (z_mux, z_mux + 1):
                m.set_block((x, 11, zz), Block.glass())
                m.set_block((x, 12, zz), Block.dust(), net=rnet)
            m.set_block((x, 12, z_mux + 2), Block.glass())
            m.set_block((x, 13, z_mux + 2), Block.dust(), net=rnet)
            m.set_block((x, 12, z_mux + 3), Block.glass())
            m.set_block((x, 13, z_mux + 3), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
            m.set_block((x, 12, z_mux + 4), Block.glass())
            m.set_block((x, 13, z_mux + 4), Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT), net=ynet)
            for s in range(13):
                m.set_block((x, 12 - s, z_mux + 5 + s), Block.solid(), net=ynet, allow_shared_solid=True)
                m.set_block((x, 13 - s, z_mux + 5 + s), Block.dust(), net=ynet)

        z_cur = z_mux + 19

    y_pos: list[Vec3] = []
    final_pref = f"st{n_stages - 1}_y"
    for i in range(width):
        x = 2 * i
        m.set_block((x, -1, z_cur), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_cur), Block.repeater(Direction.SOUTH, delay=1), net=f"{final_pref}_{i}")
        y_pos.append(Vec3(x, 0, z_cur))

    tap_ir = {zm + 5 for zm in stage_mux_zs}
    tap_nir = {zm + 7 for zm in stage_mux_zs}
    m.set_block((-7, -1, 0), Block.solid(), allow_shared_solid=True)
    m.set_block((-7, 0, 0), Block.repeater(Direction.SOUTH, delay=1), net=is_right_net)
    m.set_block((-7, -1, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((-7, 0, 1), Block.dust(), net=is_right_net)
    m.set_block((-8, -1, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((-8, 0, 1), Block.dust(), net=is_right_net)
    m.set_block((-9, -1, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((-9, 0, 1), Block.repeater(Direction.WEST, delay=1), net=is_right_net)
    m.set_block((-10, 0, 1), Block.solid(), net=is_right_net)
    m.set_block((-11, -1, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((-11, 0, 1), Block.torch(Direction.EAST), net=nright_net)

    for x_sp, net_sp, taps in ((-7, is_right_net, tap_ir), (-11, nright_net, tap_nir)):
        d_sp = 0
        z_hi = max(taps)
        for zz in range(2, z_hi + 1):
            m.set_block((x_sp, -1, zz), Block.solid(), allow_shared_solid=True)
            if zz not in taps and d_sp >= 9 and zz < z_hi:
                m.set_block((x_sp, 0, zz), Block.repeater(Direction.SOUTH, delay=1), net=net_sp)
                d_sp = 0
            else:
                m.set_block((x_sp, 0, zz), Block.dust(), net=net_sp)
                d_sp += 1

    tap_na = {zf + 2 for zf in stage_fill_zs}
    m.set_block((x_narith + 2, 13, 0), Block.glass())
    m.set_block((x_narith + 2, 14, 0), Block.repeater(Direction.WEST, delay=1), net="is_arith_in")
    m.set_block((x_narith + 1, 14, 0), Block.solid(), net="is_arith_in")
    m.set_block((x_narith, 13, 0), Block.glass())
    m.set_block((x_narith, 14, 0), Block.torch(Direction.EAST), net=narith_net)
    d_na = 0
    for zz in range(1, max(tap_na) + 1):
        m.set_block((x_narith, 13, zz), Block.glass())
        if zz not in tap_na and d_na >= 8 and zz < max(tap_na):
            m.set_block((x_narith, 14, zz), Block.repeater(Direction.SOUTH, delay=1), net=narith_net)
            d_na = 0
        else:
            m.set_block((x_narith, 14, zz), Block.dust(), net=narith_net)
            d_na += 1

    m.add_bus("a", a_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("shamt", shamt_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("is_right", (-7, 0, 0), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("is_arith", (x_narith + 2, 14, 0), PortDirection.INPUT, signal_dir=Direction.WEST)
    m.add_bus("y", y_pos, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


__all__ = ["build_sliced_shifter"]
