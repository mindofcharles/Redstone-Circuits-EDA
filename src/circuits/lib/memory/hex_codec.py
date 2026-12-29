"""Compact 4-bit binary <-> analog Signal Strength (0..15) codecs and lossless down-shaft."""

from __future__ import annotations

from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _floor_for(y: int) -> Block:
    return Block.solid() if y <= 0 else Block.glass()


def place_analog_down_step_4(
    m: Module,
    *,
    x0: int,
    y_top: int,
    z0: int,
    net: str,
) -> tuple[Vec3, Vec3]:
    """Build a 3x4x4 lossless analog (0..15) vertical down-step dropping ``y_top`` -> ``y_top - 4``.

    Input: ``(x0, y_top, z0)`` is the ``COMPARATOR(SOUTH, COMPARE)`` entry (reads from ``z0 - 1``).
    Output: ``(x0 + 2, y_top - 4, z0)`` is a ``COMPARATOR(NORTH, COMPARE)`` driving ``z0 - 1``.
    Returns ``(entry_comp_pos, exit_comp_pos)``.
    """
    y4, y3, y2, y1, y0 = y_top, y_top - 1, y_top - 2, y_top - 3, y_top - 4

    # Level y4 -> y3 (South along x0): COMP(z0) -> SOLID(z0+1) -> DUST below at y3.
    m.set_block((x0, y4 - 1, z0), _floor_for(y4), allow_shared_solid=True)
    m.set_block((x0, y4, z0), Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE), net=net)
    m.set_block((x0, y4, z0 + 1), Block.solid(), net=net)
    m.set_block((x0, y3 - 1, z0 + 1), _floor_for(y3), allow_shared_solid=True)
    m.set_block((x0, y3, z0 + 1), Block.dust(), net=net)

    # Level y3 -> y2 (South along x0): COMP(z0+2) -> SOLID(z0+3) -> DUST below at y2.
    m.set_block((x0, y3 - 1, z0 + 2), _floor_for(y3), allow_shared_solid=True)
    m.set_block((x0, y3, z0 + 2), Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE), net=net)
    m.set_block((x0, y3, z0 + 3), Block.solid(), net=net)
    m.set_block((x0, y2 - 1, z0 + 3), _floor_for(y2), allow_shared_solid=True)
    m.set_block((x0, y2, z0 + 3), Block.dust(), net=net)

    # Level y2 -> y1 (East across z0+3): COMP(x0+1) -> SOLID(x0+2) -> DUST below at y1.
    m.set_block((x0 + 1, y2 - 1, z0 + 3), _floor_for(y2), allow_shared_solid=True)
    m.set_block(
        (x0 + 1, y2, z0 + 3),
        Block.comparator(Direction.EAST, ComparatorMode.COMPARE),
        net=net,
    )
    m.set_block((x0 + 2, y2, z0 + 3), Block.solid(), net=net)
    m.set_block((x0 + 2, y1 - 1, z0 + 3), _floor_for(y1), allow_shared_solid=True)
    m.set_block((x0 + 2, y1, z0 + 3), Block.dust(), net=net)

    # Level y1 -> y0 (North along x0+2): COMP(z0+2) -> SOLID(z0+1) -> DUST below at y0 -> COMP(z0).
    m.set_block((x0 + 2, y1 - 1, z0 + 2), _floor_for(y1), allow_shared_solid=True)
    m.set_block(
        (x0 + 2, y1, z0 + 2),
        Block.comparator(Direction.NORTH, ComparatorMode.COMPARE),
        net=net,
    )
    m.set_block((x0 + 2, y1, z0 + 1), Block.solid(), net=net)
    m.set_block((x0 + 2, y0 - 1, z0 + 1), _floor_for(y0), allow_shared_solid=True)
    m.set_block((x0 + 2, y0, z0 + 1), Block.dust(), net=net)
    m.set_block((x0 + 2, y0 - 1, z0), _floor_for(y0), allow_shared_solid=True)
    m.set_block(
        (x0 + 2, y0, z0),
        Block.comparator(Direction.NORTH, ComparatorMode.COMPARE),
        net=net,
    )
    return Vec3(x0, y4, z0), Vec3(x0 + 2, y0, z0)


def build_hex_dac4() -> Module:
    """Build an 8-wide tileable 4-bit binary (pitch=2) to analog SS (0..15) DAC.

    Inputs:
    - ``d`` (4-bit bus at x=0, 2, 4, 6; y=0; z=0; signal_dir=SOUTH), bit weights 1, 2, 4, 8.

    Outputs:
    - ``out`` (1-port analog comparator at (6, 0, 10), signal_dir=SOUTH), exact strength 0..15.
    """
    m = Module("hex_dac4")

    # 1. Floor y=0: bits 0 (w=1, x=0->1) and 2 (w=4, x=4->5) computing u = 15 - 1*d0 - 4*d2.
    for bit_idx, x_in, x_gate, w in ((0, 0, 1, 1), (2, 4, 5, 4)):
        bnet = f"d_{bit_idx}"
        m.set_block((x_in, -1, 0), Block.solid(), allow_shared_solid=True)
        m.set_block((x_in, 0, 0), Block.repeater(Direction.SOUTH, delay=1), net=bnet)
        route_straight(m, (x_in, 0, 1), Direction.SOUTH, 2, net=bnet)
        m.set_block((x_gate, -1, 3), Block.solid(), allow_shared_solid=True)
        m.set_block((x_gate, 0, 3), Block.dust(), net=bnet)
        m.set_block((x_gate, -1, 4), Block.solid(), allow_shared_solid=True)
        m.set_block((x_gate, 0, 4), Block.repeater(Direction.SOUTH, delay=1), net=bnet)

        # Gated weight w*d[bit] = max(0, (0 or 15) - (15 - w))
        wnet = f"w_{bit_idx}"
        rnet = f"ref_{bit_idx}"
        m.set_block((x_gate + 2, -1, 5), Block.solid(), allow_shared_solid=True)
        m.set_block((x_gate + 2, 0, 5), Block.signal_source(15 - w), net=rnet)
        m.set_block((x_gate + 1, -1, 5), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (x_gate + 1, 0, 5),
            Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
            net=rnet,
        )
        m.set_block((x_gate, -1, 5), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (x_gate, 0, 5),
            Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
            net=wnet,
        )
        m.allow_net_coupling(bnet, wnet)
        m.allow_net_coupling(rnet, wnet)

    # Bottom West-running subtract chain at z=6: u = 15 - 4*d2 - 1*d0 at SOLID(0, 0, 6).
    m.set_block((6, -1, 6), Block.solid(), allow_shared_solid=True)
    m.set_block((6, 0, 6), Block.signal_source(15), net="u_ref15")
    m.set_block((5, -1, 6), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (5, 0, 6),
        Block.comparator(Direction.WEST, ComparatorMode.SUBTRACT),
        net="u_mid",
    )
    m.set_block((4, 0, 6), Block.solid(), net="u_mid")
    m.set_block((3, -1, 6), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (3, 0, 6),
        Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
        net="u_mid",
    )
    m.set_block((2, 0, 6), Block.solid(), net="u_mid")
    m.set_block((1, -1, 6), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (1, 0, 6),
        Block.comparator(Direction.WEST, ComparatorMode.SUBTRACT),
        net="u_val",
    )
    m.set_block((0, 0, 6), Block.solid(), net="u_val")
    m.allow_net_coupling("u_ref15", "u_mid")
    m.allow_net_coupling("w_2", "u_mid")
    m.allow_net_coupling("u_mid", "u_val")
    m.allow_net_coupling("w_0", "u_val")

    # 2. Floor y=2: bits 1 (w=2, x=2->1) and 3 (w=8, x=6->5) computing 15 - v = 15 - 2*d1 - 8*d3.
    for bit_idx, x_in, x_gate, w in ((1, 2, 1, 2), (3, 6, 5, 8)):
        bnet = f"d_{bit_idx}"
        m.set_block((x_in, -1, 0), Block.solid(), allow_shared_solid=True)
        m.set_block((x_in, 0, 0), Block.repeater(Direction.SOUTH, delay=1), net=bnet)
        m.set_block((x_in, -1, 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x_in, 0, 1), Block.dust(), net=bnet)
        m.set_block((x_in, 0, 2), Block.glass())
        m.set_block((x_in, 1, 2), Block.dust(), net=bnet)
        m.set_block((x_in, 1, 3), Block.glass())
        m.set_block((x_in, 2, 3), Block.dust(), net=bnet)
        m.set_block((x_gate, 1, 3), Block.glass())
        m.set_block((x_gate, 2, 3), Block.dust(), net=bnet)
        m.set_block((x_gate, 1, 4), Block.glass())
        m.set_block((x_gate, 2, 4), Block.repeater(Direction.SOUTH, delay=1), net=bnet)

        wnet = f"w_{bit_idx}"
        rnet = f"ref_{bit_idx}"
        m.set_block((x_gate + 2, 1, 5), Block.glass())
        m.set_block((x_gate + 2, 2, 5), Block.signal_source(15 - w), net=rnet)
        m.set_block((x_gate + 1, 1, 5), Block.glass())
        m.set_block(
            (x_gate + 1, 2, 5),
            Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
            net=rnet,
        )
        m.set_block((x_gate, 1, 5), Block.glass())
        m.set_block(
            (x_gate, 2, 5),
            Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
            net=wnet,
        )
        m.allow_net_coupling(bnet, wnet)
        m.allow_net_coupling(rnet, wnet)

    # Top West-running subtract chain at y=2, z=6: 15 - v at SOLID(0, 2, 6).
    m.set_block((6, 1, 6), Block.glass())
    m.set_block((6, 2, 6), Block.signal_source(15), net="v_ref15")
    m.set_block((5, 1, 6), Block.glass())
    m.set_block(
        (5, 2, 6),
        Block.comparator(Direction.WEST, ComparatorMode.SUBTRACT),
        net="v_mid",
    )
    m.set_block((4, 2, 6), Block.solid(), net="v_mid")
    m.set_block((3, 1, 6), Block.glass())
    m.set_block(
        (3, 2, 6),
        Block.comparator(Direction.WEST, ComparatorMode.COMPARE),
        net="v_mid",
    )
    m.set_block((2, 2, 6), Block.solid(), net="v_mid")
    m.set_block((1, 1, 6), Block.glass())
    m.set_block(
        (1, 2, 6),
        Block.comparator(Direction.WEST, ComparatorMode.SUBTRACT),
        net="inv_v",
    )
    m.set_block((0, 2, 6), Block.solid(), net="inv_v")
    m.allow_net_coupling("v_ref15", "v_mid")
    m.allow_net_coupling("w_3", "v_mid")
    m.allow_net_coupling("v_mid", "inv_v")
    m.allow_net_coupling("w_1", "inv_v")

    # 3. Drop (15 - v) losslessly from (0, 2, 6) to (4, 0, 8) via strong-SOLID -> DUST below.
    m.set_block((0, 1, 7), Block.glass())
    m.set_block(
        (0, 2, 7),
        Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
        net="inv_v",
    )
    m.set_block((0, 2, 8), Block.solid(), net="inv_v")
    m.set_block((1, 1, 8), Block.glass())
    m.set_block(
        (1, 2, 8),
        Block.comparator(Direction.EAST, ComparatorMode.COMPARE),
        net="inv_v",
    )
    m.set_block((2, 2, 8), Block.solid(), net="inv_v")
    m.set_block((2, 0, 8), Block.glass())
    m.set_block((2, 1, 8), Block.dust(), net="inv_v")
    m.set_block((3, 0, 8), Block.glass())
    m.set_block(
        (3, 1, 8),
        Block.comparator(Direction.EAST, ComparatorMode.COMPARE),
        net="inv_v",
    )
    m.set_block((4, 1, 8), Block.solid(), net="inv_v")
    m.set_block((4, -1, 8), Block.solid(), allow_shared_solid=True)
    m.set_block((4, 0, 8), Block.dust(), net="inv_v")

    # Invert (15 - v) -> v at (5, 0, 8) -> (5, 0, 9).
    m.set_block((5, -1, 7), Block.solid(), allow_shared_solid=True)
    m.set_block((5, 0, 7), Block.signal_source(15), net="v_inv15")
    m.set_block((5, -1, 8), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (5, 0, 8),
        Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
        net="v_val",
    )
    m.set_block((5, -1, 9), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (5, 0, 9),
        Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
        net="v_val",
    )
    m.allow_net_coupling("v_inv15", "v_val")
    m.allow_net_coupling("inv_v", "v_val")

    # 4. Route u from (0, 0, 6) to (4, 0, 10), compute (u - v) = (15 - val) at (5, 0, 10), invert -> val at (6, 0, 10).
    m.set_block((0, -1, 7), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 0, 7), Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE), net="u_val")
    m.set_block((0, 0, 8), Block.solid(), net="u_val")
    m.set_block((0, -1, 9), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 0, 9), Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE), net="u_val")
    m.set_block((0, 0, 10), Block.solid(), net="u_val")
    m.set_block((1, -1, 10), Block.solid(), allow_shared_solid=True)
    m.set_block((1, 0, 10), Block.comparator(Direction.EAST, ComparatorMode.COMPARE), net="u_val")
    m.set_block((2, 0, 10), Block.solid(), net="u_val")
    m.set_block((3, -1, 10), Block.solid(), allow_shared_solid=True)
    m.set_block((3, 0, 10), Block.comparator(Direction.EAST, ComparatorMode.COMPARE), net="u_val")
    m.set_block((4, 0, 10), Block.solid(), net="u_val")

    m.set_block((5, -1, 10), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (5, 0, 10),
        Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
        net="inv_out",
    )
    m.allow_net_coupling("u_val", "inv_out")
    m.allow_net_coupling("v_val", "inv_out")

    m.set_block((6, -1, 9), Block.solid(), allow_shared_solid=True)
    m.set_block((6, 0, 9), Block.signal_source(15), net="out_ref15")
    m.set_block((6, -1, 10), Block.solid(), allow_shared_solid=True)
    m.set_block(
        (6, 0, 10),
        Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
        net="out",
    )
    m.allow_net_coupling("out_ref15", "out")
    m.allow_net_coupling("inv_out", "out")

    m.add_bus(
        "d",
        [Vec3(0, 0, 0), Vec3(2, 0, 0), Vec3(4, 0, 0), Vec3(6, 0, 0)],
        PortDirection.INPUT,
        signal_dir=Direction.SOUTH,
    )
    m.add_port("out", (6, 0, 10), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


def build_hex_adc4(*, glass_floor: bool = False) -> Module:
    """Build an 8-wide tileable analog SS (0..15) to 4-bit binary (pitch=2) SAR ADC.

    Inputs:
    - ``in`` (1-port analog comparator at (3, 0, 0), signal_dir=SOUTH), strength 0..15.

    Outputs:
    - ``q`` (4-bit bus at x=0, 2, 4, 6; y=0; z=23; signal_dir=SOUTH), bit weights 1, 2, 4, 8.
    """
    m = Module("hex_adc4")
    xs = 3
    fl = Block.glass() if glass_floor else Block.solid()

    # Entry comparator at (3, 0, 0) isolates the input before Stage 3 starts at z0=1.
    m.set_block((xs, -1, 0), fl, allow_shared_solid=True)
    m.set_block(
        (xs, 0, 0),
        Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
        net="s3",
    )

    # Three 5-deep SAR subtraction stages along spine x=3 with alternating sides (+1, -1, +1):
    # Stage 3 (w=8, z=1..5, East -> x=6), Stage 2 (w=4, z=6..10, West -> x=0), Stage 1 (w=2, z=11..15, East -> x=6).
    stage_specs = [
        (1, 8, 3, +1, "s3", "s2"),
        (6, 4, 2, -1, "s2", "s1"),
        (11, 2, 1, +1, "s1", "s0"),
    ]

    for z0, weight, bit_idx, side, in_net, out_net in stage_specs:
        b_dir = Direction.EAST if side > 0 else Direction.WEST
        back_dir = Direction.WEST if side > 0 else Direction.EAST
        bnet = f"b_{bit_idx}"
        tref = f"thr_{bit_idx}"
        wref = f"wref_{bit_idx}"
        wnet = f"subw_{bit_idx}"

        # Spine: COMP(z0) -> SOLID(z0+1) -> COMP(z0+2) -> COMP(z0+3) -> COMP_SUB(z0+4)
        m.set_block((xs, -1, z0), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (xs, 0, z0),
            Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
            net=in_net,
        )
        m.set_block((xs, 0, z0 + 1), Block.solid(), net=in_net)
        m.set_block((xs, -1, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (xs, 0, z0 + 2),
            Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
            net=in_net,
        )
        m.set_block((xs, -1, z0 + 3), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (xs, 0, z0 + 3),
            Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
            net=in_net,
        )
        m.set_block((xs, -1, z0 + 4), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (xs, 0, z0 + 4),
            Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
            net=out_net,
        )
        m.allow_net_coupling(in_net, out_net)
        m.allow_net_coupling(wnet, out_net)

        # Threshold compare branch: barrel(weight) at z0-1 -> COMP(SOUTH) at z0 -> side of COMP(b_dir) at z0+1.
        m.set_block((xs + side, -1, z0 - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xs + side, 0, z0 - 1), Block.signal_source(weight), net=tref)
        m.set_block((xs + side, -1, z0), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (xs + side, 0, z0),
            Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
            net=tref,
        )
        m.set_block((xs + side, -1, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (xs + side, 0, z0 + 1),
            Block.comparator(b_dir, ComparatorMode.COMPARE),
            net=bnet,
        )
        m.allow_net_coupling(in_net, bnet)
        m.allow_net_coupling(tref, bnet)

        m.set_block((xs + 2 * side, -1, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xs + 2 * side, 0, z0 + 1), Block.repeater(b_dir, delay=1), net=bnet)
        m.set_block((xs + 3 * side, 0, z0 + 1), Block.solid(), net=bnet)

        # Route clean 0/15 bit South along x = xs + 3*side, then West/East into weight subtractor at z0+4.
        m.set_block((xs + 3 * side, -1, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (xs + 3 * side, 0, z0 + 2),
            Block.repeater(Direction.SOUTH, delay=1),
            net=bnet,
        )
        m.set_block((xs + 3 * side, -1, z0 + 3), Block.solid(), allow_shared_solid=True)
        m.set_block((xs + 3 * side, 0, z0 + 3), Block.dust(), net=bnet)
        m.set_block((xs + 3 * side, -1, z0 + 4), Block.solid(), allow_shared_solid=True)
        m.set_block((xs + 3 * side, 0, z0 + 4), Block.dust(), net=bnet)
        m.set_block((xs + 2 * side, -1, z0 + 4), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (xs + 2 * side, 0, z0 + 4),
            Block.repeater(back_dir, delay=1),
            net=bnet,
        )

        # Weight subtractor: max(0, bit - (15 - weight)) = weight * bit into spine side at (xs, 0, z0+4).
        m.set_block((xs + side, -1, z0 + 2), Block.solid(), allow_shared_solid=True)
        m.set_block((xs + side, 0, z0 + 2), Block.signal_source(15 - weight), net=wref)
        m.set_block((xs + side, -1, z0 + 3), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (xs + side, 0, z0 + 3),
            Block.comparator(Direction.SOUTH, ComparatorMode.COMPARE),
            net=wref,
        )
        m.set_block((xs + side, -1, z0 + 4), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (xs + side, 0, z0 + 4),
            Block.comparator(back_dir, ComparatorMode.SUBTRACT),
            net=wnet,
        )
        m.allow_net_coupling(bnet, wnet)
        m.allow_net_coupling(wref, wnet)

    # Extract b_3 (from (6, 0, 5) up to y=2, straight South along x=6, drop to (6, 0, 23)).
    m.set_block((6, 0, 6), Block.glass())
    m.set_block((6, 1, 6), Block.dust(), net="b_3")
    m.set_block((6, 1, 7), Block.glass())
    m.set_block((6, 2, 7), Block.dust(), net="b_3")
    route_straight(m, (6, 2, 8), Direction.SOUTH, 11, support=Block.glass(), repeater_interval=8, net="b_3")
    m.set_block((6, 1, 20), Block.solid(), net="b_3", allow_shared_solid=True)
    m.set_block((6, 2, 20), Block.dust(), net="b_3")
    m.set_block((6, 0, 21), Block.solid(), net="b_3", allow_shared_solid=True)
    m.set_block((6, 1, 21), Block.dust(), net="b_3")
    m.set_block((6, -1, 22), Block.solid(), allow_shared_solid=True)
    m.set_block((6, 0, 22), Block.dust(), net="b_3")
    m.set_block((6, -1, 23), Block.solid(), allow_shared_solid=True)
    m.set_block((6, 0, 23), Block.repeater(Direction.SOUTH, delay=1), net="b_3")

    # Extract b_2 (from (0, 0, 10) up to y=2, East to x=4 at z=12, South along x=4, drop to (4, 0, 23)).
    m.set_block((0, 0, 11), Block.glass())
    m.set_block((0, 1, 11), Block.dust(), net="b_2")
    m.set_block((0, 1, 12), Block.glass())
    m.set_block((0, 2, 12), Block.dust(), net="b_2")
    route_straight(
        m,
        (1, 2, 12),
        Direction.EAST,
        3,
        support=Block.glass(),
        repeater_interval=8,
        dust_since_refresh=5,
        net="b_2",
    )
    m.set_block((4, 1, 13), Block.glass())
    m.set_block((4, 2, 13), Block.repeater(Direction.SOUTH, delay=1), net="b_2")
    route_straight(
        m,
        (4, 2, 14),
        Direction.SOUTH,
        5,
        support=Block.glass(),
        repeater_interval=8,
        net="b_2",
    )
    m.set_block((4, 1, 20), Block.solid(), net="b_2", allow_shared_solid=True)
    m.set_block((4, 2, 20), Block.dust(), net="b_2")
    m.set_block((4, 0, 21), Block.solid(), net="b_2", allow_shared_solid=True)
    m.set_block((4, 1, 21), Block.dust(), net="b_2")
    m.set_block((4, -1, 22), Block.solid(), allow_shared_solid=True)
    m.set_block((4, 0, 22), Block.dust(), net="b_2")
    m.set_block((4, -1, 23), Block.solid(), allow_shared_solid=True)
    m.set_block((4, 0, 23), Block.repeater(Direction.SOUTH, delay=1), net="b_2")

    # Extract b_0 (remainder s0 exiting (3, 0, 15) -> REPEATER at (3, 0, 16) -> West to x=0 -> South to (0, 0, 23)).
    m.set_block((3, -1, 16), Block.solid(), allow_shared_solid=True)
    m.set_block((3, 0, 16), Block.repeater(Direction.SOUTH, delay=1), net="b_0")
    m.allow_net_coupling("s0", "b_0")
    m.set_block((3, -1, 17), Block.solid(), allow_shared_solid=True)
    m.set_block((3, 0, 17), Block.dust(), net="b_0")
    route_straight(m, (2, 0, 17), Direction.WEST, 2, net="b_0")
    route_straight(m, (0, 0, 18), Direction.SOUTH, 4, net="b_0")
    m.set_block((0, -1, 23), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 0, 23), Block.repeater(Direction.SOUTH, delay=1), net="b_0")

    # Extract b_1 (from (6, 0, 15) -> x=5 -> South to z=19 -> West under b_2 to x=2 -> South to (2, 0, 23)).
    m.set_block((6, -1, 16), Block.solid(), allow_shared_solid=True)
    m.set_block((6, 0, 16), Block.dust(), net="b_1")
    m.set_block((5, -1, 16), Block.solid(), allow_shared_solid=True)
    m.set_block((5, 0, 16), Block.dust(), net="b_1")
    m.set_block((5, -1, 17), Block.solid(), allow_shared_solid=True)
    m.set_block((5, 0, 17), Block.repeater(Direction.SOUTH, delay=1), net="b_1")
    m.set_block((5, -1, 18), Block.solid(), allow_shared_solid=True)
    m.set_block((5, 0, 18), Block.dust(), net="b_1")
    m.set_block((5, -1, 19), Block.solid(), allow_shared_solid=True)
    m.set_block((5, 0, 19), Block.dust(), net="b_1")
    route_straight(m, (4, 0, 19), Direction.WEST, 2, net="b_1")
    route_straight(m, (2, 0, 20), Direction.SOUTH, 2, net="b_1")
    m.set_block((2, -1, 23), Block.solid(), allow_shared_solid=True)
    m.set_block((2, 0, 23), Block.repeater(Direction.SOUTH, delay=1), net="b_1")

    # Replace remaining y=-1 floor solids with glass when glass_floor=True for zero-gap Y=4 stacking.
    if glass_floor:
        for pos, blk in list(m._blocks.items()):
            if pos.y == -1 and blk == Block.solid():
                m._blocks[pos] = Block.glass()

    m.add_port("in", (3, 0, 0), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus(
        "q",
        [Vec3(0, 0, 23), Vec3(2, 0, 23), Vec3(4, 0, 23), Vec3(6, 0, 23)],
        PortDirection.OUTPUT,
        signal_dir=Direction.SOUTH,
    )
    return m


__all__ = [
    "build_hex_adc4",
    "build_hex_dac4",
    "place_analog_down_step_4",
]
