"""2-wide (col_pitch=2) bit-permutation layers and SRA fill rail for the sliced barrel shifter."""

from __future__ import annotations

from rsceda.hdl.module import Module
from rsceda.sim.types import Block, ComparatorMode, Direction


def place_1x1_riser(
    m: Module,
    *,
    x: int,
    z: int,
    y_bot: int,
    y_top: int,
    net: str,
) -> None:
    """Build a non-inverting 1x1 torch tower from ``y_bot`` up to ``y_top`` (``(y_top - y_bot) % 4 == 0``)."""
    m.set_block((x, y_bot, z), Block.solid(), net=net)
    for yt in range(y_bot + 1, y_top, 2):
        m.set_block((x, yt, z), Block.torch(Direction.DOWN), net=net)
        m.set_block((x, yt + 1, z), Block.solid(), net=net)


def place_sra_fill_rail(
    m: Module,
    *,
    width: int,
    shift: int,
    y_base: int,
    z0: int,
    z_fill: int,
    z_end: int,
    prefix: str,
    in_net_fn,
    out_net_fn,
    narith_net: str,
    narith_src_x: int,
) -> None:
    """Route ``fill = in[width - 1] & ~narith`` across upper ``shift`` bits on ``y_base + 2`` at ``z_fill``."""
    x_msb = 2 * (width - 1)
    x_col = x_msb + 3
    sign_net = f"{prefix}_sign"
    fill_net = f"{prefix}_fill"
    m.allow_net_coupling(in_net_fn(width - 1), sign_net)
    m.allow_net_coupling(f"{prefix}_s{width - 1}", sign_net)
    m.allow_net_coupling(sign_net, fill_net)
    m.allow_net_coupling(narith_net, fill_net)

    m.set_block((x_msb + 1, y_base + 3, z0 + 1), Block.glass())
    m.set_block((x_msb + 1, y_base + 4, z0 + 1), Block.repeater(Direction.EAST, delay=1), net=sign_net)
    m.set_block((x_msb + 2, y_base + 3, z0 + 1), Block.glass())
    m.set_block((x_msb + 2, y_base + 4, z0 + 1), Block.dust(), net=sign_net)

    sdist = 0
    for zz in range(z0 + 1, z_fill - 1):
        is_drop = zz == z_fill - 2
        m.set_block(
            (x_col, y_base + 3, zz),
            Block.solid() if is_drop else Block.glass(),
            net=sign_net if is_drop else None,
            allow_shared_solid=True,
        )
        if not is_drop and sdist >= 10 and zz < z_fill - 3:
            m.set_block((x_col, y_base + 4, zz), Block.repeater(Direction.SOUTH, delay=1), net=sign_net)
            sdist = 0
        else:
            m.set_block((x_col, y_base + 4, zz), Block.dust(), net=sign_net)
            sdist += 1
    m.set_block((x_col, y_base + 2, z_fill - 1), Block.solid(), net=sign_net, allow_shared_solid=True)
    m.set_block((x_col, y_base + 3, z_fill - 1), Block.dust(), net=sign_net)
    m.set_block((x_col, y_base + 1, z_fill), Block.glass())
    m.set_block((x_col, y_base + 2, z_fill), Block.dust(), net=sign_net)
    m.set_block((x_msb + 2, y_base + 1, z_fill), Block.glass())
    m.set_block((x_msb + 2, y_base + 2, z_fill), Block.repeater(Direction.WEST, delay=1), net=sign_net)

    m.set_block((x_msb + 1, y_base + 1, z_fill), Block.glass())
    m.set_block(
        (x_msb + 1, y_base + 2, z_fill),
        Block.comparator(Direction.WEST, ComparatorMode.SUBTRACT),
        net=fill_net,
    )
    for xx in range(narith_src_x - 1, x_msb, -1):
        m.set_block((xx, y_base + 1, z_fill + 2), Block.glass())
        if xx == narith_src_x - 1:
            m.set_block((xx, y_base + 2, z_fill + 2), Block.repeater(Direction.WEST, delay=1), net=narith_net)
        else:
            m.set_block((xx, y_base + 2, z_fill + 2), Block.dust(), net=narith_net)
    m.set_block((x_msb + 1, y_base + 1, z_fill + 1), Block.glass())
    m.set_block((x_msb + 1, y_base + 2, z_fill + 1), Block.repeater(Direction.NORTH, delay=1), net=narith_net)

    x_min = 2 * (width - shift)
    fdist = 0
    for xx in range(x_msb, x_min - 1, -1):
        is_tap = xx % 2 == 0
        m.set_block(
            (xx, y_base + 1, z_fill),
            Block.solid() if is_tap else Block.glass(),
            net=fill_net if is_tap else None,
            allow_shared_solid=True,
        )
        if not is_tap and fdist >= 9 and xx > x_min:
            m.set_block((xx, y_base + 2, z_fill), Block.repeater(Direction.WEST, delay=1), net=fill_net)
            fdist = 0
        else:
            m.set_block((xx, y_base + 2, z_fill), Block.dust(), net=fill_net)
            fdist += 1
        if is_tap:
            d = xx // 2
            m.allow_net_coupling(fill_net, out_net_fn(d))
            m.set_block((xx, y_base, z_fill + 1), Block.solid(), net=fill_net, allow_shared_solid=True)
            m.set_block((xx, y_base + 1, z_fill + 1), Block.dust(), net=fill_net)
            for zz in range(z_fill + 2, z_end):
                m.set_block((xx, y_base - 1, zz), Block.glass())
                if zz == z_fill + 3:
                    m.set_block((xx, y_base, zz), Block.repeater(Direction.SOUTH, delay=1), net=fill_net)
                else:
                    m.set_block((xx, y_base, zz), Block.dust(), net=fill_net)
            m.set_block((xx, y_base - 1, z_end), Block.glass())
            m.set_block((xx, y_base, z_end), Block.repeater(Direction.SOUTH, delay=1), net=fill_net)


def place_shift_perm(
    m: Module,
    *,
    width: int,
    shift: int,
    y_base: int,
    z0: int,
    is_right: bool,
    prefix: str,
    in_net_fn,
    out_net_fn,
    narith_net: str | None = None,
    narith_src_x: int = 0,
) -> int:
    """Route a 2-wide bit permutation ``dst = src ± shift`` with optional SRA fill rail."""
    n_tracks = max(1, min(shift + 1, width - shift))
    z_fill = z0 + 3 + 3 * n_tracks
    z_end = z_fill + 4

    pairs: list[tuple[int, int, int]] = []
    if not is_right:
        for s in range(width - shift):
            pairs.append((s, s + shift, s % n_tracks))
    else:
        for s in range(shift, width):
            pairs.append((s, s - shift, s % n_tracks))

    for s, d, tr in pairs:
        xs = 2 * s
        xd = 2 * d
        zt = z0 + 3 + 3 * tr
        net = f"{prefix}_s{s}"
        m.allow_net_coupling(in_net_fn(s), net)
        m.allow_net_coupling(net, out_net_fn(d))

        m.set_block((xs, y_base + 3, z0), Block.glass())
        m.set_block((xs, y_base + 4, z0), Block.repeater(Direction.SOUTH, delay=1), net=net)
        dist = 0
        for zz in range(z0 + 1, zt - 1):
            is_drop_start = zz == zt - 2
            m.set_block(
                (xs, y_base + 3, zz),
                Block.solid() if is_drop_start else Block.glass(),
                net=net if is_drop_start else None,
                allow_shared_solid=True,
            )
            if not is_drop_start and dist >= 10 and zz < zt - 3:
                m.set_block((xs, y_base + 4, zz), Block.repeater(Direction.SOUTH, delay=1), net=net)
                dist = 0
            else:
                m.set_block((xs, y_base + 4, zz), Block.dust(), net=net)
                dist += 1
        m.set_block((xs, y_base + 2, zt - 1), Block.solid(), net=net, allow_shared_solid=True)
        m.set_block((xs, y_base + 3, zt - 1), Block.dust(), net=net)

        step = 1 if xd > xs else -1
        hdir = Direction.EAST if step > 0 else Direction.WEST
        hdist = dist + 2
        x_cur = xs
        while True:
            is_end = x_cur == xd
            m.set_block(
                (x_cur, y_base + 1, zt),
                Block.solid() if is_end else Block.glass(),
                net=net if is_end else None,
                allow_shared_solid=True,
            )
            if x_cur != xs and not is_end and hdist >= 9 and abs(xd - x_cur) >= 1:
                m.set_block((x_cur, y_base + 2, zt), Block.repeater(hdir, delay=1), net=net)
                hdist = 0
            else:
                m.set_block((x_cur, y_base + 2, zt), Block.dust(), net=net)
                hdist += 1
            if is_end:
                break
            x_cur += step

        m.set_block((xd, y_base, zt + 1), Block.solid(), net=net, allow_shared_solid=True)
        m.set_block((xd, y_base + 1, zt + 1), Block.dust(), net=net)
        odist = 0
        for zz in range(zt + 2, z_end):
            m.set_block((xd, y_base - 1, zz), Block.glass())
            if zz == zt + 2:
                m.set_block((xd, y_base, zz), Block.dust(), net=net)
                odist = 1
            elif zz == zt + 3:
                m.set_block((xd, y_base, zz), Block.repeater(Direction.SOUTH, delay=1), net=net)
                odist = 0
            elif odist >= 10 and zz < z_end - 1:
                m.set_block((xd, y_base, zz), Block.repeater(Direction.SOUTH, delay=1), net=net)
                odist = 0
            else:
                m.set_block((xd, y_base, zz), Block.dust(), net=net)
                odist += 1
        m.set_block((xd, y_base - 1, z_end), Block.glass())
        m.set_block((xd, y_base, z_end), Block.repeater(Direction.SOUTH, delay=1), net=net)

    if is_right:
        assert narith_net is not None
        place_sra_fill_rail(
            m,
            width=width,
            shift=shift,
            y_base=y_base,
            z0=z0,
            z_fill=z_fill,
            z_end=z_end,
            prefix=prefix,
            in_net_fn=in_net_fn,
            out_net_fn=out_net_fn,
            narith_net=narith_net,
            narith_src_x=narith_src_x,
        )

    return z_end


__all__ = ["place_1x1_riser", "place_shift_perm", "place_sra_fill_rail"]
