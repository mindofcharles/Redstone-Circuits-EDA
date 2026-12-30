"""Level-sensitive D-Latch, rising-edge Master-Slave DFF, and N-bit clocked Register."""

from __future__ import annotations

from circuits.lib.common.gates import build_and_gate, build_or_gate
from circuits.lib.legacy.layout import LayoutConfig, resolve_layout
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def build_d_latch() -> Module:
    """Build a compact 4x2x3 level-sensitive D-Latch using Minecraft repeater locking.

    Inputs (West edge, y=1): ``d`` at (0, 1, 0), ``we`` at (0, 1, 2).
    Output (East edge, y=1): ``q`` at (3, 1, 0).
    """
    m = Module("d_latch")
    m.fill((0, 0, 0), (3, 0, 2), Block.solid())

    m.set_block((0, 1, 0), Block.dust(), net="d")
    m.set_block((1, 1, 0), Block.repeater(Direction.EAST, delay=1), net="d")
    m.set_block((2, 1, 0), Block.repeater(Direction.EAST, delay=1), net="q")
    m.set_block((3, 1, 0), Block.dust(), net="q")

    m.set_block((0, 1, 2), Block.dust(), net="we")
    m.set_block((1, 1, 2), Block.target(), net="we")
    m.set_block((2, 1, 2), Block.torch(Direction.WEST), net="nwe")
    m.set_block((2, 1, 1), Block.repeater(Direction.NORTH, delay=1), net="nwe")

    m.allow_net_coupling("d", "q")
    m.allow_net_coupling("nwe", "q")

    m.add_port("d", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("we", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("q", (3, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_d_flip_flop() -> Module:
    """Build a compact 7x2x3 rising-edge-triggered Master-Slave D Flip-Flop.

    Inputs (West edge, y=1): ``d`` at (0, 1, 0), ``clk`` at (0, 1, 2).
    Output (East edge, y=1): ``q`` at (6, 1, 0).
    """
    m = Module("d_flip_flop")
    m.fill((0, 0, 0), (6, 0, 2), Block.solid())

    m.set_block((0, 1, 0), Block.dust(), net="d")
    m.set_block((1, 1, 0), Block.repeater(Direction.EAST, delay=1), net="d")
    m.set_block((2, 1, 0), Block.repeater(Direction.EAST, delay=1), net="master")
    m.set_block((3, 1, 0), Block.repeater(Direction.EAST, delay=2), net="master")
    m.set_block((4, 1, 0), Block.dust(), net="master")
    m.set_block((5, 1, 0), Block.repeater(Direction.EAST, delay=1), net="q")
    m.set_block((6, 1, 0), Block.dust(), net="q")

    m.set_block((0, 1, 2), Block.dust(), net="clk")
    m.set_block((1, 1, 2), Block.dust(), net="clk")
    m.set_block((2, 1, 2), Block.dust(), net="clk")
    m.set_block((2, 1, 1), Block.repeater(Direction.NORTH, delay=1), net="clk")

    m.set_block((3, 1, 2), Block.dust(), net="clk")
    m.set_block((4, 1, 2), Block.target(), net="clk")
    m.set_block((5, 1, 2), Block.torch(Direction.WEST), net="nclk")
    m.set_block((5, 1, 1), Block.repeater(Direction.NORTH, delay=1), net="nclk")

    m.allow_net_coupling("d", "master")
    m.allow_net_coupling("clk", "master")
    m.allow_net_coupling("master", "q")
    m.allow_net_coupling("nclk", "q")

    m.add_port("d", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("clk", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("q", (6, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_compact_dff() -> Module:
    """Build a 5x2x3 GLASS-floored rising-edge master-slave DFF with South clock at (1, 1, 2)."""
    m = Module("dff5_sclk")
    for x in range(5):
        m.set_block((x, 0, 0), Block.glass())
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="d_in")
    m.set_block((1, 1, 0), Block.repeater(Direction.EAST, delay=1), net="master")
    m.set_block((2, 1, 0), Block.dust(), net="master")
    m.set_block((3, 1, 0), Block.repeater(Direction.EAST, delay=1), net="master")
    m.set_block((4, 1, 0), Block.repeater(Direction.EAST, delay=1), net="q_out")

    for pos in ((1, 0, 1), (4, 0, 1), (1, 0, 2), (2, 0, 2), (4, 0, 2)):
        m.set_block(pos, Block.glass())
    m.set_block((1, 1, 2), Block.dust(), net="clk")
    m.set_block((1, 1, 1), Block.repeater(Direction.NORTH, delay=1), net="clk")
    m.set_block((2, 1, 2), Block.target(), net="clk")
    m.set_block((3, 1, 2), Block.torch(Direction.WEST), net="n_clk")
    m.set_block((4, 1, 2), Block.dust(), net="n_clk")
    m.set_block((4, 1, 1), Block.repeater(Direction.NORTH, delay=1), net="n_clk")

    m.allow_net_coupling("d_in", "master")
    m.allow_net_coupling("clk", "master")
    m.allow_net_coupling("master", "q_out")
    m.allow_net_coupling("n_clk", "q_out")

    m.add_port("d", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("clk", (1, 1, 2), PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_port("q", (4, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def _build_compact_register(width: int) -> Module:
    """Build a compact 1- or 2-deck vertically staggered rising-edge register."""
    num_decks = 2 if width >= 8 else 1
    y_step = 4
    m = Module(f"register_{width}b")
    dff_unit = build_compact_dff()

    # Control header aligned to x = 0..11, z = -10..-7 (matching _wire_register_ctrl pin spacing):
    #   we  at (4, 1, -10) -> rot_cw=1: (+10, 1, 4)
    #   rst at (0, 1,  -8) -> rot_cw=1: ( +8, 1, 0)
    #   clk at (8, 1,  -7) -> rot_cw=1: ( +7, 1, 8)
    or_g = m.place(build_or_gate(), at=(4, 0, -10), name="ctrl_or")
    and_g = m.place(build_and_gate(), at=(8, 0, -9), name="ctrl_and")
    m.set_block((7, 0, -9), Block.solid(), allow_shared_solid=True)
    m.set_block((7, 1, -9), Block.dust(), net="en_or")
    m.allow_net_coupling("ctrl_or.out", "en_or")
    m.allow_net_coupling("en_or", "ctrl_and.in_a")

    # rst input at (0, 1, -8): feeds ctrl_or.in_b East and climbs to rst_spine at (1, 3, -4).
    m.fill((0, 0, -8), (3, 0, -8), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 1, -8), Block.repeater(Direction.EAST, delay=1), net="rst_in")
    for x in (1, 2, 3):
        m.set_block((x, 1, -8), Block.dust(), net="rst_in")
    m.allow_net_coupling("rst_in", "ctrl_or.in_b")

    m.set_block((1, 0, -7), Block.solid(), allow_shared_solid=True)
    m.set_block((1, 1, -7), Block.repeater(Direction.SOUTH, delay=1), net="rst_spine")
    m.allow_net_coupling("rst_in", "rst_spine")
    m.set_block((1, 0, -6), Block.solid(), allow_shared_solid=True)
    m.set_block((1, 1, -6), Block.dust(), net="rst_spine")
    m.set_block((1, 1, -5), Block.glass())
    m.set_block((1, 2, -5), Block.dust(), net="rst_spine")
    m.set_block((1, 2, -4), Block.glass())
    m.set_block((1, 3, -4), Block.dust(), net="rst_spine")
    m.set_block((1, 2, -3), Block.glass())
    m.set_block((1, 3, -3), Block.dust(), net="rst_spine")
    m.set_block((1, 2, -2), Block.glass())
    m.set_block((1, 3, -2), Block.repeater(Direction.SOUTH, delay=1), net="rst_spine")
    m.set_block((1, 2, -1), Block.solid(), allow_shared_solid=True)
    m.set_block((1, 3, -1), Block.solid(), net="rst_spine")

    # clk_en from ctrl_and.out (11, 1, -8): climbs at x=12 to y=3, runs South to z=-1, West to (6, 3, -1).
    m.set_block((12, 0, -8), Block.solid(), allow_shared_solid=True)
    m.set_block((12, 1, -8), Block.dust(), net="clk_en")
    m.allow_net_coupling("ctrl_and.out", "clk_en")
    m.set_block((12, 1, -7), Block.glass())
    m.set_block((12, 2, -7), Block.dust(), net="clk_en")
    m.set_block((12, 2, -6), Block.glass())
    m.set_block((12, 3, -6), Block.dust(), net="clk_en")
    route_straight(
        m, (12, 3, -5), Direction.SOUTH, 4, support=Block.glass(), dust_since_refresh=3, net="clk_en"
    )
    route_straight(
        m, (11, 3, -1), Direction.WEST, 3, support=Block.glass(), dust_since_refresh=7, net="clk_en"
    )
    m.set_block((7, 2, -1), Block.glass())
    m.set_block((7, 3, -1), Block.repeater(Direction.WEST, delay=1), net="clk_en")
    m.set_block((6, 2, -1), Block.solid(), allow_shared_solid=True)
    m.set_block((6, 3, -1), Block.solid(), net="clk_en")

    # Vertical +4 non-inverting risers for Deck 1 at z = -1 (isolated from rot_cw=1 clk drop).
    if num_decks == 2:
        for rx, rnet in ((1, "rst_spine"), (6, "clk_en")):
            for yt in (4, 6):
                m.set_block((rx, yt, -1), Block.torch(Direction.DOWN), net=rnet)
                m.set_block((rx, yt + 1, -1), Block.solid(), net=rnet)

    d_positions: list[Vec3] = [Vec3(0, 0, 0)] * width
    q_positions: list[Vec3] = [Vec3(0, 0, 0)] * width
    x_q_exit = 13 if num_decks == 2 else 8

    for d in range(num_decks):
        y0 = d * y_step
        floor_blk = Block.solid() if d == 0 else Block.glass()
        deck_bits = [i for i in range(width) if (i % num_decks) == d]
        if not deck_bits:
            continue

        z_bases = {i: 1 + 4 * (i // num_decks) + (2 * d) for i in deck_bits}
        rst_tap_zs = {z_bases[i] for i in deck_bits}
        clk_tap_zs = {z_bases[i] + 5 for i in deck_bits}
        z_rst_end = max(rst_tap_zs)
        z_clk_end = max(clk_tap_zs)

        # Deck rst_spine along (1, y0 + 3, z = 0 .. z_rst_end).
        m.set_block((1, y0 + 2, 0), Block.glass())
        m.set_block((1, y0 + 3, 0), Block.repeater(Direction.SOUTH, delay=1), net="rst_spine")
        dist_r = 0
        for z in range(1, z_rst_end + 1):
            if z in rst_tap_zs:
                m.set_block((1, y0 + 2, z), Block.solid(), net="rst_spine")
                m.set_block((1, y0 + 3, z), Block.dust(), net="rst_spine")
                dist_r += 1
            elif dist_r >= 8 and z < z_rst_end:
                m.set_block((1, y0 + 2, z), Block.glass())
                m.set_block((1, y0 + 3, z), Block.repeater(Direction.SOUTH, delay=1), net="rst_spine")
                dist_r = 0
            else:
                m.set_block((1, y0 + 2, z), Block.glass())
                m.set_block((1, y0 + 3, z), Block.dust(), net="rst_spine")
                dist_r += 1

        # Deck clk_en spine along (6, y0 + 3, z = 0 .. z_clk_end).
        m.set_block((6, y0 + 2, 0), Block.glass())
        m.set_block((6, y0 + 3, 0), Block.repeater(Direction.SOUTH, delay=1), net="clk_en")
        dist_c = 0
        for z in range(1, z_clk_end + 1):
            if z in clk_tap_zs:
                m.set_block((6, y0 + 2, z), Block.solid(), net="clk_en")
                m.set_block((6, y0 + 3, z), Block.dust(), net="clk_en")
                dist_c += 1
            elif dist_c >= 8 and z < z_clk_end:
                m.set_block((6, y0 + 2, z), Block.glass())
                m.set_block((6, y0 + 3, z), Block.repeater(Direction.SOUTH, delay=1), net="clk_en")
                dist_c = 0
            else:
                m.set_block((6, y0 + 2, z), Block.glass())
                m.set_block((6, y0 + 3, z), Block.dust(), net="clk_en")
                dist_c += 1

        for i in deck_bits:
            z0 = z_bases[i]
            z_d = z0 + 2
            z_clk_drop = z0 + 5
            d_net = f"d_{i}"
            deff_net = f"deff_{i}"
            q_net = f"q_{i}"

            for x in range(4):
                m.set_block((x, y0, z_d), floor_blk, allow_shared_solid=True)
            m.set_block((0, y0 + 1, z_d), Block.repeater(Direction.EAST, delay=1), net=d_net)
            m.set_block((1, y0 + 1, z_d), Block.dust(), net=d_net)
            m.set_block(
                (2, y0 + 1, z_d),
                Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
                net=deff_net,
            )
            m.set_block((3, y0 + 1, z_d), Block.dust(), net=deff_net)
            m.allow_net_coupling(d_net, deff_net)
            m.allow_net_coupling("rst_spine", deff_net)

            # Drop rst from (1, y0 + 3, z0) -> (2, y0 + 2, z0) on SOLID(2, y0 + 1, z0) -> REPEATER(SOUTH).
            m.set_block((2, y0, z0), floor_blk, allow_shared_solid=True)
            m.set_block((2, y0 + 1, z0), Block.solid(), net="rst_spine")
            m.set_block((2, y0 + 2, z0), Block.dust(), net="rst_spine")
            m.set_block((2, y0, z0 + 1), floor_blk, allow_shared_solid=True)
            m.set_block((2, y0 + 1, z0 + 1), Block.repeater(Direction.SOUTH, delay=1), net="rst_spine")

            # Drop clk_en from (6, y0 + 3, z_clk_drop) -> (5, y0 + 2, z_clk_drop) -> diagonal into dff.clk.
            m.set_block((5, y0 + 1, z_clk_drop), Block.solid(), net="clk_en")
            m.set_block((5, y0 + 2, z_clk_drop), Block.dust(), net="clk_en")

            dff = m.place(dff_unit, at=(4, y0, z_d), name=f"dff{i}")
            m.allow_net_coupling(deff_net, f"dff{i}.d_in")
            m.allow_net_coupling("clk_en", f"dff{i}.clk")

            d_positions[i] = Vec3(0, y0 + 1, z_d)
            if num_decks == 1:
                q_positions[i] = dff.port_pos("q")
            elif d == 0:
                m.allow_net_coupling(f"dff{i}.q_out", q_net)
                for xq in range(9, x_q_exit + 1):
                    m.set_block((xq, 0, z_d), Block.solid(), allow_shared_solid=True)
                    m.set_block((xq, 1, z_d), Block.dust(), net=q_net)
                q_positions[i] = Vec3(x_q_exit, 1, z_d)
            else:
                # Deck 1 exits at y = 5 -> drop East across x = 9..13 down to (13, 1, z_d)!
                m.allow_net_coupling(f"dff{i}.q_out", q_net)
                for step in range(5):
                    sx = 9 + step
                    sy = 5 - step
                    m.set_block((sx, sy - 1, z_d), Block.solid(), net=q_net, allow_shared_solid=True)
                    m.set_block((sx, sy, z_d), Block.dust(), net=q_net)
                q_positions[i] = Vec3(x_q_exit, 1, z_d)

    m.add_bus("d", d_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("we", or_g.port_pos("a"), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("rst", (0, 1, -8), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("clk", and_g.port_pos("b"), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("q", q_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_register(
    width: int,
    *,
    slice_pitch: int | None = None,
    layout: LayoutConfig | str | None = None,
) -> Module:
    """Build a ``width``-bit rising-edge register with write-enable ``we`` and synchronous ``rst``."""
    if width < 1:
        raise ValueError("width must be at least 1")
    cfg = resolve_layout(layout)
    if cfg.alu_unified_core and slice_pitch is None:
        return _build_compact_register(width)
    eff_pitch = cfg.register_slice_pitch if slice_pitch is None else slice_pitch
    pitch = max(eff_pitch, 4)

    m = Module(f"register_{width}b")
    dff_unit = build_d_flip_flop()

    or_g = m.place(build_or_gate(), at=(-5, 0, -10), name="ctrl_or")
    and_g = m.place(build_and_gate(), at=(-1, 0, -9), name="ctrl_and")
    m.set_block((-2, 0, -9), Block.solid(), allow_shared_solid=True)
    m.set_block((-2, 1, -9), Block.dust(), net="en_or")
    m.allow_net_coupling("ctrl_or.out", "en_or")
    m.allow_net_coupling("en_or", "ctrl_and.in_a")

    m.set_block((3, 1, -8), Block.glass())
    m.set_block((3, 2, -8), Block.dust(), net="clk_en")
    m.set_block((4, 2, -8), Block.glass())
    m.set_block((4, 3, -8), Block.dust(), net="clk_en")
    m.set_block((5, 2, -8), Block.glass())
    m.set_block((5, 3, -8), Block.dust(), net="clk_en")
    m.allow_net_coupling("ctrl_and.out", "clk_en")

    m.fill((-9, 0, -8), (-6, 0, -8), Block.solid(), allow_shared_solid=True)
    m.set_block((-9, 1, -8), Block.repeater(Direction.EAST, delay=1), net="rst_in")
    for x in (-8, -7, -6):
        m.set_block((x, 1, -8), Block.dust(), net="rst_in")
    m.allow_net_coupling("rst_in", "ctrl_or.in_b")

    m.set_block((-8, 0, -7), Block.solid(), allow_shared_solid=True)
    m.set_block((-8, 1, -7), Block.repeater(Direction.SOUTH, delay=1), net="rst_spine")
    m.allow_net_coupling("rst_in", "rst_spine")
    m.set_block((-8, 0, -6), Block.solid(), allow_shared_solid=True)
    m.set_block((-8, 1, -6), Block.dust(), net="rst_spine")
    m.set_block((-8, 1, -5), Block.glass())
    m.set_block((-8, 2, -5), Block.dust(), net="rst_spine")
    m.set_block((-7, 2, -5), Block.glass())
    m.set_block((-7, 3, -5), Block.dust(), net="rst_spine")
    r_rst = route_straight(
        m,
        (-6, 3, -5),
        Direction.EAST,
        7,
        support=Block.glass(),
        repeater_interval=10,
        dust_since_refresh=2,
        net="rst_spine",
    )

    z_rst_end = (width - 1) * pitch
    rst_tap_zs = {i * pitch for i in range(width)}
    dist_r = r_rst.dust_since_refresh
    for z in range(-4, z_rst_end + 1):
        if z in rst_tap_zs:
            m.set_block((1, 2, z), Block.solid(), net="rst_spine")
            m.set_block((1, 3, z), Block.dust(), net="rst_spine")
            dist_r += 1
        elif dist_r >= 9 and z < z_rst_end:
            m.set_block((1, 2, z), Block.glass())
            m.set_block((1, 3, z), Block.repeater(Direction.SOUTH, delay=1), net="rst_spine")
            dist_r = 0
        else:
            m.set_block((1, 2, z), Block.glass())
            m.set_block((1, 3, z), Block.dust(), net="rst_spine")
            dist_r += 1

    z_clk_end = (width - 1) * pitch + 4
    clk_tap_zs = {i * pitch + 4 for i in range(width)}
    dist_c = 3
    for z in range(-7, z_clk_end + 1):
        if z in clk_tap_zs:
            m.set_block((5, 2, z), Block.solid(), net="clk_en")
            m.set_block((5, 3, z), Block.dust(), net="clk_en")
            dist_c += 1
        elif dist_c >= 9 and z < z_clk_end:
            m.set_block((5, 2, z), Block.glass())
            m.set_block((5, 3, z), Block.repeater(Direction.SOUTH, delay=1), net="clk_en")
            dist_c = 0
        else:
            m.set_block((5, 2, z), Block.glass())
            m.set_block((5, 3, z), Block.dust(), net="clk_en")
            dist_c += 1

    d_positions: list[Vec3] = []
    q_positions: list[Vec3] = []

    for i in range(width):
        z0 = i * pitch
        z_d = z0 + 2
        z_clk = z0 + 4
        d_net = f"d_{i}"
        deff_net = f"deff_{i}"

        m.fill((0, 0, z_d), (7, 0, z_d), Block.solid(), allow_shared_solid=True)
        m.set_block((0, 1, z_d), Block.repeater(Direction.EAST, delay=1), net=d_net)
        m.set_block((1, 1, z_d), Block.dust(), net=d_net)
        m.set_block(
            (2, 1, z_d),
            Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
            net=deff_net,
        )
        for x in range(3, 8):
            m.set_block((x, 1, z_d), Block.dust(), net=deff_net)
        m.allow_net_coupling(d_net, deff_net)
        m.allow_net_coupling("rst_spine", deff_net)

        m.set_block((2, 0, z0), Block.solid(), allow_shared_solid=True)
        m.set_block((2, 1, z0), Block.solid(), net="rst_spine")
        m.set_block((2, 2, z0), Block.dust(), net="rst_spine")
        m.set_block((2, 0, z0 + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((2, 1, z0 + 1), Block.repeater(Direction.SOUTH, delay=1), net="rst_spine")

        m.set_block((6, 0, z_clk), Block.solid(), allow_shared_solid=True)
        m.set_block((6, 1, z_clk), Block.solid(), net="clk_en")
        m.set_block((6, 2, z_clk), Block.dust(), net="clk_en")
        m.set_block((7, 0, z_clk), Block.solid(), allow_shared_solid=True)
        m.set_block((7, 1, z_clk), Block.repeater(Direction.EAST, delay=1), net="clk_en")

        dff = m.place(dff_unit, at=(8, 0, z_d), name=f"dff{i}")
        m.allow_net_coupling(deff_net, f"dff{i}.d")
        m.allow_net_coupling("clk_en", f"dff{i}.clk")

        d_positions.append(Vec3(0, 1, z_d))
        q_positions.append(dff.port_pos("q"))

    m.add_bus("d", d_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("we", or_g.port_pos("a"), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("rst", (-9, 1, -8), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("clk", and_g.port_pos("b"), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("q", q_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
