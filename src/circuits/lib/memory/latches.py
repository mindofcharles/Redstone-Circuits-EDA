"""Level-sensitive D-Latch, rising-edge Master-Slave DFF, and N-bit clocked Register."""

from __future__ import annotations

from circuits.lib.gates import build_and_gate, build_or_gate
from circuits.lib.layout import LayoutConfig, resolve_layout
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
