"""Ultra-dense 3D vertical-stack binary N:1 bus multiplexers (2:1, 3:1, 4:1, 8:1, ...).

Architecture (100% pure deterministic Redstone subset: no pistons, no observers):
- Input words stack vertically at ``y_pitch = 2`` inside a razor-thin ``D = 7`` blade
  (``z = -1..5``), reusing the flush ``x_pitch = 1`` vertical torch-tower NOR decoder,
  mirrored-pair ``COMPARATOR(SOUTH, SUBTRACT)`` row gates, and 1-deep X-zigzag ``GLASS``
  diode ``R_bus`` from ``dense_binary_ram``.
- For ``num_inputs = 3``, word 2 omits the ``sel[0]`` literal so both ``sel = 2`` and
  ``sel = 3`` cleanly select input ``c`` (matching ``sel1 ? c : (sel0 ? b : a)``).
"""

from __future__ import annotations

from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3

_LETTER_NAMES = ("a", "b", "c", "d", "e", "f", "g", "h")


def _place_mux_refresh_slice(
    m: Module,
    *,
    num_pairs: int,
    width: int,
    y_ref: int,
    x_dec0: int,
    sel_bits: int,
    sel_pitch: int = 1,
) -> None:
    """Insert a 2-block-tall ``R_bus`` + decoder refresh slice on ``y_ref .. y_ref + 1``."""
    for k in range(sel_bits):
        xk = x_dec0 + sel_pitch * k
        for zt, net in ((0, f"sel_t_{k}"), (4, f"sel_c_{k}")):
            m.set_block((xk, y_ref, zt), Block.solid(), net=net)
            m.set_block((xk, y_ref + 1, zt), Block.torch(Direction.DOWN), net=net)

    for p in range(num_pairs):
        for side in (0, 1):
            bit = 2 * p + side
            if bit >= width:
                continue
            xb = 6 * p + (0 if side == 0 else 4)
            xi = 6 * p + (1 if side == 0 else 3)
            rnet = f"rbus_{bit}"

            m.set_block((xb, y_ref - 1, 4), Block.glass(), allow_overwrite=True)
            m.set_block((xb, y_ref, 4), Block.dust(), net=rnet)
            m.set_block((xb, y_ref - 1, 3), Block.glass())
            m.set_block((xb, y_ref, 3), Block.repeater(Direction.NORTH, delay=1), net=rnet)
            m.set_block((xb, y_ref, 2), Block.solid(), net=rnet)
            m.set_block((xi, y_ref - 1, 2), Block.glass())
            m.set_block((xi, y_ref, 2), Block.dust(), net=rnet)
            m.set_block((xi, y_ref, 3), Block.glass())
            m.set_block((xi, y_ref + 1, 3), Block.dust(), net=rnet)
            m.set_block((xi, y_ref, 4), Block.glass())
            m.set_block((xi, y_ref + 1, 4), Block.dust(), net=rnet)


def build_dense_mux(
    num_inputs: int,
    width: int,
    *,
    input_order: tuple[int, ...] | None = None,
    strict_select: bool = False,
) -> Module:
    """Build an ultra-dense 3D vertical-stack ``num_inputs``:1 multiplexer of ``width`` bits.

    ``input_order`` optionally lists the logical input indices from bottom to top.
    The select encoding and bus names still follow the logical indices.
    With ``strict_select``, out-of-range select codes leave the output low.

    Ports:
    - ``sel`` (``ceil(log2(num_inputs))``-bit INPUT, ``signal_dir=SOUTH``); for 2:1, exposed
      as scalar port ``sel``; for 3:1/4:1, exposed as bus ``sel`` (2-bit).
    - Input buses: ``in_0 .. in_{N-1}`` (or ``a, b`` for 2:1, ``a, b, c`` for 3:1,
      ``a, b, c, d`` for 4:1), all ``signal_dir=SOUTH``.
    - ``y`` (``width``-bit OUTPUT, ``signal_dir=SOUTH``).
    """
    if num_inputs < 2:
        raise ValueError("num_inputs must be >= 2")
    if width < 1:
        raise ValueError("width must be >= 1")
    order = tuple(range(num_inputs)) if input_order is None else input_order
    if sorted(order) != list(range(num_inputs)):
        raise ValueError("input_order must be a permutation of the input indices")

    sel_bits = (num_inputs - 1).bit_length()
    sel_pitch = 2 if sel_bits >= 2 else 1
    num_pairs = (width + 1) // 2
    x_dec0 = -(sel_pitch * (sel_bits - 1) + 1) - 2

    m = Module(f"dense_mux{num_inputs}_{width}")

    # 1. Flush vertical torch-tower decoder base on y = 1..2 (z = -1..4)
    sel_positions: list[Vec3] = []
    for k in range(sel_bits):
        xk = x_dec0 + sel_pitch * k
        t_net = f"sel_t_{k}"
        c_net = f"sel_c_{k}"
        m.allow_net_coupling(t_net, c_net)

        m.set_block((xk, 0, -1), Block.solid(), allow_shared_solid=True)
        m.set_block((xk, 1, -1), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
        m.set_block((xk, 1, 0), Block.solid(), net=t_net)
        m.set_block((xk, 2, 0), Block.torch(Direction.DOWN), net=t_net)

        m.set_block((xk, 1, 1), Block.torch(Direction.NORTH), net=c_net)
        m.set_block((xk, 0, 2), Block.solid(), allow_shared_solid=True)
        m.set_block((xk, 1, 2), Block.repeater(Direction.SOUTH, delay=1), net=c_net)
        m.set_block((xk, 0, 3), Block.solid(), allow_shared_solid=True)
        m.set_block((xk, 1, 3), Block.repeater(Direction.SOUTH, delay=1), net=c_net)
        m.set_block((xk, 1, 4), Block.solid(), net=c_net)
        m.set_block((xk, 2, 4), Block.torch(Direction.DOWN), net=c_net)
        sel_positions.append(Vec3(xk, 1, -1))

    # 2. Stack input slices vertically at y_pitch = 2 starting at y = 3
    input_positions: list[list[Vec3]] = [[] for _ in order]
    y_cur = 3
    y_top_word = 3
    words_since_ref = 0
    ref_limit = 7

    for row, w in enumerate(order):
        if words_since_ref == ref_limit:
            _place_mux_refresh_slice(
                m,
                num_pairs=num_pairs,
                width=width,
                y_ref=y_cur,
                x_dec0=x_dec0,
                sel_bits=sel_bits,
                sel_pitch=sel_pitch,
            )
            y_cur += 2
            words_since_ref = 0
            ref_limit = 5

        y_w = y_cur
        pol = ((y_w - 1) // 2) % 2
        is_top = row == num_inputs - 1
        sel_net = f"nsel_{w}"
        rd_net = f"nrd_{w}"
        m.allow_net_coupling(sel_net, rd_net)

        # The default three-way selector gives c priority when both select bits are high.
        skip_bit0 = num_inputs == 3 and w == 2 and not strict_select
        for k in range(sel_bits):
            xk = x_dec0 + sel_pitch * k
            t_net = f"sel_t_{k}"
            c_net = f"sel_c_{k}"
            m.set_block((xk, y_w, 0), Block.solid(), net=t_net)
            m.set_block((xk, y_w, 4), Block.solid(), net=c_net)
            if not is_top:
                m.set_block((xk, y_w + 1, 0), Block.torch(Direction.DOWN), net=t_net)
                m.set_block((xk, y_w + 1, 4), Block.torch(Direction.DOWN), net=c_net)
            if skip_bit0 and k == 0:
                continue
            bit_val = (w >> k) & 1
            if bit_val == pol:
                m.set_block((xk, y_w - 1, 1), Block.glass())
                m.set_block((xk, y_w, 1), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
                m.allow_net_coupling(t_net, sel_net)
            else:
                m.set_block((xk, y_w - 1, 3), Block.glass())
                m.set_block((xk, y_w, 3), Block.repeater(Direction.NORTH, delay=1), net=c_net)
                m.allow_net_coupling(c_net, sel_net)

        for xx in range(x_dec0, -1):
            m.set_block((xx, y_w - 1, 2), Block.glass())
            m.set_block((xx, y_w, 2), Block.dust(), net=sel_net)
        for zz in (3, 4):
            m.set_block((-2, y_w - 1, zz), Block.glass())
            m.set_block((-2, y_w, zz), Block.repeater(Direction.SOUTH, delay=1), net=rd_net)
        for xx in (-2, -1):
            m.set_block((xx, y_w - 1, 5), Block.glass())
            m.set_block((xx, y_w, 5), Block.dust(), net=rd_net)

        w_in_pos: list[Vec3] = []
        for p in range(num_pairs):
            xp = 6 * p
            has_hi = (2 * p + 1) < width
            last_pair = p == num_pairs - 1

            # ~RD[w] rail along z = 5 -> North along xp + 2 into SOLID(xp + 2, y_w, 2)
            for dx in range(6):
                if dx == 5 and last_pair:
                    continue
                m.set_block((xp + dx, y_w - 1, 5), Block.glass())
                if dx in (0, 1, 3, 4):
                    m.set_block((xp + dx, y_w, 5), Block.repeater(Direction.EAST, delay=1), net=rd_net)
                else:
                    m.set_block((xp + dx, y_w, 5), Block.dust(), net=rd_net)
            for zz in (4, 3):
                m.set_block((xp + 2, y_w - 1, zz), Block.glass())
                m.set_block((xp + 2, y_w, zz), Block.repeater(Direction.NORTH, delay=1), net=rd_net)
            m.set_block((xp + 2, y_w, 2), Block.solid(), net=rd_net)

            for side in (0, 1):
                if side == 1 and not has_hi:
                    continue
                bit = 2 * p + side
                xb = xp + (0 if side == 0 else 4)
                xi = xp + (1 if side == 0 else 3)
                sdir = Direction.WEST if side == 0 else Direction.EAST
                inet = f"in{w}_{bit}"
                gnet = f"g{w}_{bit}"
                rnet = f"rbus_{bit}"
                m.allow_net_coupling(inet, gnet)
                m.allow_net_coupling(rd_net, gnet)
                m.allow_net_coupling(gnet, rnet)

                m.set_block((xb, y_w - 1, 1), Block.glass())
                m.set_block((xb, y_w, 1), Block.repeater(Direction.SOUTH, delay=1), net=inet)
                m.set_block((xi, y_w - 1, 2), Block.glass())
                m.set_block((xi, y_w, 2), Block.repeater(sdir, delay=1), net=rd_net)
                m.set_block((xb, y_w - 1, 2), Block.glass())
                m.set_block(
                    (xb, y_w, 2),
                    Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
                    net=gnet,
                )
                m.set_block((xb, y_w, 3), Block.solid(), net=gnet)
                m.set_block((xb, y_w - 1, 4), Block.glass())
                m.set_block((xb, y_w, 4), Block.dust(), net=rnet)
                if not is_top:
                    m.set_block((xi, y_w, 4), Block.glass())
                    m.set_block((xi, y_w + 1, 4), Block.dust(), net=rnet)

                w_in_pos.append(Vec3(xb, y_w, 1))

        input_positions[w] = w_in_pos
        y_top_word = y_w
        y_cur += 2
        words_since_ref += 1

    # 3. Top R_bus output repeaters
    y_out = y_top_word + 1
    y_positions: list[Vec3] = []
    for p in range(num_pairs):
        for side in (0, 1):
            bit = 2 * p + side
            if bit >= width:
                continue
            xb = 6 * p + (0 if side == 0 else 4)
            xi = 6 * p + (1 if side == 0 else 3)
            rnet = f"rbus_{bit}"
            m.set_block((xi, y_top_word, 4), Block.glass())
            m.set_block((xi, y_out, 4), Block.dust(), net=rnet)
            m.set_block((xb, y_out, 4), Block.glass())
            m.set_block((xb, y_out + 1, 4), Block.dust(), net=rnet)
            m.set_block((xb, y_out, 5), Block.glass())
            m.set_block((xb, y_out + 1, 5), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
            y_positions.append(Vec3(xb, y_out + 1, 5))

    if sel_bits == 1:
        m.add_port("sel", sel_positions[0], PortDirection.INPUT, signal_dir=Direction.SOUTH)
    else:
        m.add_bus("sel", sel_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)

    for w, pos_list in enumerate(input_positions):
        pname = _LETTER_NAMES[w] if num_inputs <= 4 else f"in_{w}"
        m.add_bus(pname, pos_list, PortDirection.INPUT, signal_dir=Direction.SOUTH)

    m.add_bus("y", y_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


__all__ = ["build_dense_mux"]
