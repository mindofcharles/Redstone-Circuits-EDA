"""Compact cascaded 3:1 and 4:1 bus multiplexers built from 3D 1-bit Mux2 cells."""

from __future__ import annotations

from circuits.lib.legacy.mux import build_mux2
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3


def _build_sel_spine(
    m: Module,
    *,
    x_spine: int,
    tap_zs: set[int],
    net: str,
) -> Vec3:
    """Build an elevated South-running select spine at ``(x_spine, 4, 0..max_z)``."""
    spine_end_z = max(tap_zs)
    m.set_block((x_spine, 3, 0), Block.glass())
    m.set_block((x_spine, 4, 0), Block.repeater(Direction.SOUTH, delay=1), net=net)
    dist = 0
    for z in range(1, spine_end_z + 1):
        if z in tap_zs:
            m.set_block((x_spine, 3, z), Block.solid(), net=net)
            m.set_block((x_spine, 4, z), Block.dust(), net=net)
            dist += 1
        elif dist >= 8 and z < spine_end_z:
            m.set_block((x_spine, 3, z), Block.glass())
            m.set_block((x_spine, 4, z), Block.repeater(Direction.SOUTH, delay=1), net=net)
            dist = 0
        else:
            m.set_block((x_spine, 3, z), Block.glass())
            m.set_block((x_spine, 4, z), Block.dust(), net=net)
            dist += 1
    return Vec3(x_spine, 4, 0)


def _drop_sel_west(m: Module, *, x_spine: int, z_sel: int, net: str, target_net: str) -> None:
    """Drop select signal West from ``(x_spine, 4, z_sel)`` down to ``(x_spine - 4, 1, z_sel)``."""
    m.set_block((x_spine - 1, 3, z_sel), Block.solid(), net=net)
    m.set_block((x_spine - 1, 4, z_sel), Block.dust(), net=net)
    m.set_block((x_spine - 2, 2, z_sel), Block.solid(), net=net)
    m.set_block((x_spine - 2, 3, z_sel), Block.dust(), net=net)
    m.set_block((x_spine - 3, 1, z_sel), Block.solid(), net=net)
    m.set_block((x_spine - 3, 2, z_sel), Block.dust(), net=net)
    m.set_block((x_spine - 4, 0, z_sel), Block.solid(), allow_shared_solid=True)
    m.set_block((x_spine - 4, 1, z_sel), Block.dust(), net=net)
    m.allow_net_coupling(net, target_net)


def build_bus_mux3(width: int) -> Module:
    """Build a compact ``width``-bit 3-to-1 bus mux (``sel1 ? c : (sel0 ? b : a)``).

    Eliminates the intermediate return corridor and backplane tracks between stage-1 and
    stage-2 Mux2 units. Slices tile along +Z at ``slice_pitch = 6``:
    - ``a[i]`` at ``(0, 1, 6*i)``, ``b[i]`` at ``(0, 1, 6*i + 2)``, ``c[i]`` at ``(0, 1, 6*i + 4)``
    - ``sel0`` at ``(11, 4, 0)``, ``sel1`` at ``(24, 4, 0)`` (``signal_dir=SOUTH``)
    - ``out[i]`` at ``(25, 1, 6*i)`` (``signal_dir=EAST``)
    """
    if width < 1:
        raise ValueError("width must be at least 1")

    pitch = 6
    m = Module(f"bus_mux3_{width}b")
    unit = build_mux2()

    a_pos: list[Vec3] = []
    b_pos: list[Vec3] = []
    c_pos: list[Vec3] = []
    out_pos: list[Vec3] = []

    for i in range(width):
        z0 = i * pitch
        u01 = m.place(unit, at=(0, 0, z0), name=f"s1_{i}")
        utop = m.place(unit, at=(13, 0, z0), name=f"s2_{i}")

        a_pos.append(u01.port_pos("a"))
        b_pos.append(u01.port_pos("b"))
        c_pos.append(Vec3(0, 1, z0 + 4))

        # Direct bridge s1_{i}.out (9,1,z0) -> s2_{i}.a (13,1,z0)
        mid_a = f"mida_{i}"
        for x in (10, 11, 12):
            m.set_block((x, 0, z0), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0), Block.dust(), net=mid_a)
        m.allow_net_coupling(f"s1_{i}.out", mid_a)
        m.allow_net_coupling(mid_a, f"s2_{i}.path_a")

        # Direct pass-through c[i] along z0 + 4 (x = 0..12), turn North at x = 12 -> s2_{i}.b (13,1,z0+2)
        c_net = f"c_{i}"
        for x in range(13):
            m.set_block((x, 0, z0 + 4), Block.solid(), allow_shared_solid=True)
            if x in (0, 9):
                m.set_block((x, 1, z0 + 4), Block.repeater(Direction.EAST, delay=1), net=c_net)
            else:
                m.set_block((x, 1, z0 + 4), Block.dust(), net=c_net)
        for zt in (z0 + 3, z0 + 2):
            m.set_block((12, 0, zt), Block.solid(), allow_shared_solid=True)
            m.set_block((12, 1, zt), Block.dust(), net=c_net)
        m.allow_net_coupling(c_net, f"s2_{i}.path_b")

        # Extend s2_{i}.out (22,1,z0) East under sel1 spine (x=24) to exit at (25,1,z0)
        out_net = f"out_{i}"
        for x in (23, 24, 25):
            m.set_block((x, 0, z0), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0), Block.dust(), net=out_net)
        m.allow_net_coupling(f"s2_{i}.out", out_net)
        out_pos.append(Vec3(25, 1, z0))

        _drop_sel_west(m, x_spine=11, z_sel=z0 + 2, net="sel0_sp", target_net=f"s1_{i}.sel")
        _drop_sel_west(m, x_spine=24, z_sel=z0 + 2, net="sel1_sp", target_net=f"s2_{i}.sel")

    tap_zs = {i * pitch + 2 for i in range(width)}
    p_sel0 = _build_sel_spine(m, x_spine=11, tap_zs=tap_zs, net="sel0_sp")
    p_sel1 = _build_sel_spine(m, x_spine=24, tap_zs=tap_zs, net="sel1_sp")

    m.add_bus("a", a_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("b", b_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("c", c_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("sel0", p_sel0, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("sel1", p_sel1, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("out", out_pos, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_bus_mux4(width: int) -> Module:
    """Build a compact ``width``-bit 4-to-1 bus mux (``sel1 ? (sel0 ? d : c) : (sel0 ? b : a)``).

    Eliminates both intermediate stage-1 return corridors and 2*``width`` backplane tracks.
    Slices tile along +Z at ``slice_pitch = 8``:
    - ``a[i]``, ``b[i]``, ``c[i]``, ``d[i]`` at ``z = 8*i + {0, 2, 4, 6}``
    - ``sel0`` at ``(11, 4, 0)``, ``sel1`` at ``(24, 4, 0)`` (``signal_dir=SOUTH``)
    - ``out[i]`` at ``(25, 1, 8*i)`` (``signal_dir=EAST``)
    """
    if width < 1:
        raise ValueError("width must be at least 1")

    pitch = 8
    m = Module(f"bus_mux4_{width}b")
    unit = build_mux2()

    a_pos: list[Vec3] = []
    b_pos: list[Vec3] = []
    c_pos: list[Vec3] = []
    d_pos: list[Vec3] = []
    out_pos: list[Vec3] = []
    sel0_taps: set[int] = set()
    sel1_taps: set[int] = set()

    for i in range(width):
        z0 = i * pitch
        u01 = m.place(unit, at=(0, 0, z0), name=f"s01_{i}")
        u23 = m.place(unit, at=(0, 0, z0 + 4), name=f"s23_{i}")
        utop = m.place(unit, at=(13, 0, z0), name=f"stop_{i}")

        a_pos.append(u01.port_pos("a"))
        b_pos.append(u01.port_pos("b"))
        c_pos.append(u23.port_pos("a"))
        d_pos.append(u23.port_pos("b"))

        mid_a = f"mida_{i}"
        for x in (10, 11, 12):
            m.set_block((x, 0, z0), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0), Block.dust(), net=mid_a)
        m.allow_net_coupling(f"s01_{i}.out", mid_a)
        m.allow_net_coupling(mid_a, f"stop_{i}.path_a")

        mid_b = f"midb_{i}"
        for x in (10, 11, 12):
            m.set_block((x, 0, z0 + 4), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0 + 4), Block.dust(), net=mid_b)
        for zt in (z0 + 3, z0 + 2):
            m.set_block((12, 0, zt), Block.solid(), allow_shared_solid=True)
            m.set_block((12, 1, zt), Block.dust(), net=mid_b)
        m.allow_net_coupling(f"s23_{i}.out", mid_b)
        m.allow_net_coupling(mid_b, f"stop_{i}.path_b")

        out_net = f"out_{i}"
        for x in (23, 24, 25):
            m.set_block((x, 0, z0), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0), Block.dust(), net=out_net)
        m.allow_net_coupling(f"stop_{i}.out", out_net)
        out_pos.append(Vec3(25, 1, z0))

        _drop_sel_west(m, x_spine=11, z_sel=z0 + 2, net="sel0_sp", target_net=f"s01_{i}.sel")
        _drop_sel_west(m, x_spine=11, z_sel=z0 + 6, net="sel0_sp", target_net=f"s23_{i}.sel")
        _drop_sel_west(m, x_spine=24, z_sel=z0 + 2, net="sel1_sp", target_net=f"stop_{i}.sel")
        sel0_taps.add(z0 + 2)
        sel0_taps.add(z0 + 6)
        sel1_taps.add(z0 + 2)

    p_sel0 = _build_sel_spine(m, x_spine=11, tap_zs=sel0_taps, net="sel0_sp")
    p_sel1 = _build_sel_spine(m, x_spine=24, tap_zs=sel1_taps, net="sel1_sp")

    m.add_bus("a", a_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("b", b_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("c", c_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("d", d_pos, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("sel0", p_sel0, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("sel1", p_sel1, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("out", out_pos, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
