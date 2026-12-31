"""Bidirectional barrel shifter with fixed bus tracks and folded stages."""

from __future__ import annotations

from circuits.lib.mux.dense_mux import build_dense_mux
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import place_glass_ladder, place_rising_trace
from rsceda.sim.types import Block, Direction, Vec3


def _diagonal_tracks(xs: list[int], shift: int) -> dict[int, list[tuple[int, int]]]:
    """Move parallel lanes sideways while maintaining one block of isolation."""
    side = 1 if shift > 0 else -1
    lanes = sorted(
        (side * xs[i], side * xs[i + shift], i)
        for i in range(len(xs))
        if 0 <= i + shift < len(xs)
    )
    current = {bit: start for start, _, bit in lanes}
    previous = current
    tracks = {bit: [(side * start, 4)] for start, _, bit in lanes}
    z = 4
    row = 0
    while any(current[bit] != target for _, target, bit in lanes):
        ends = {}
        for index, (_, target, bit) in enumerate(lanes):
            start = current[bit]
            end = min(target, start + 2)
            if index + 1 < len(lanes):
                neighbor = lanes[index + 1][2]
                # Leave a gap on this row and avoid touching the neighbor's previous row.
                end = min(end, current[neighbor] - 2, previous[neighbor] - 1)
            tracks[bit].extend((side * x, z) for x in range(start + 1, end + 1))
            tracks[bit].append((side * end, z + 1))
            ends[bit] = end
        previous, current = current, ends
        z += 1
        row += 1
        if row % 4 == 0:
            # A straight section gives repeaters room even on densely staggered lanes.
            for bit, x in current.items():
                tracks[bit].extend(((side * x, z + 1), (side * x, z + 2)))
            previous = current
            z += 2
    return tracks


def _place_supported(m: Module, pos: Vec3, block: Block, net: str) -> None:
    m.set_block(pos.down(), Block.glass())
    m.set_block(pos, block, net=net)


def _build_stage(mux: Module, distance: int) -> Module:
    xs = [p.x for p in mux.buses["a"].positions]
    width = len(xs)
    right = _diagonal_tracks(xs, -distance)
    left = _diagonal_tracks(xs, distance)
    z_mux = max(track[-1][1] for track in (*right.values(), *left.values())) + 2
    m = Module(f"shift_{width}_by_{distance}")
    selection = m.place(mux, at=(0, -2, z_mux), name="selection")

    for bit, x in enumerate(xs):
        net = f"data_{bit}"
        _place_supported(m, Vec3(x, 0, 0), Block.repeater(Direction.SOUTH), net)
        branches = [(1, "a", bit, [(x, 4)])]
        if bit >= distance:
            branches.append((3, "b", bit - distance, right[bit]))
        if bit + distance < width:
            branches.append((5, "c", bit + distance, left[bit]))
        place_glass_ladder(m, (x, 0, 1), Direction.SOUTH, branches[-1][0], net=net)
        for y, bus, sink, track in branches:
            _place_supported(m, Vec3(x, y, 3), Block.repeater(Direction.SOUTH), net)
            tail_x, tail_z = track[-1]
            path = [Vec3(tx, y, z) for tx, z in track]
            path.extend(Vec3(tail_x, y, z) for z in range(tail_z + 1, z_mux + 1))
            place_rising_trace(m, path, net=net)
            m.allow_net_coupling(net, m._nets[selection.bus_positions(bus)[sink]])

    # The vacated right-shift bits receive one driven fill value. Empty
    # left-shift inputs read zero from the corresponding selector row.
    fill_taps = set(xs[-distance:])
    for x in range(xs[-distance], xs[-1] + 2):
        block = Block.dust() if x in fill_taps else Block.repeater(Direction.WEST)
        _place_supported(m, Vec3(x, 3, z_mux), block, "fill")
    for pos in selection.bus_positions("b")[-distance:]:
        m.allow_net_coupling("fill", m._nets[pos])

    m.add_bus("data", [Vec3(x, 0, 0) for x in xs], PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("fill", (xs[-1] + 1, 3, z_mux), PortDirection.INPUT, signal_dir=Direction.WEST)
    for name in ("sel", "y"):
        bus = selection.bus(name)
        m.add_bus(name, bus.positions, bus.direction, signal_dir=bus.signal_dir)
    return m


def build_dense_barrel_shifter(width: int) -> Module:
    """Build fixed bypass, right-shift, and left-shift tracks for a power-of-two width.

    Each two-bit field of ``sel`` controls one stage, starting with shift by one.
    The field values 0, 1, and 2 select bypass, right, and left. The matching
    ``fill`` bit supplies the high bits for that stage's right shift.
    """
    if width < 2 or width & (width - 1):
        raise ValueError("Barrel shifter width must be a power of two and at least 2")
    mux = build_dense_mux(3, width)
    m = Module(f"dense_barrel_shifter_{width}")
    stages = []
    select_pins = []
    select_directions = []
    fill_pins = []
    y = z = 0
    for i in range(width.bit_length() - 1):
        instance = m.place(_build_stage(mux, 1 << i), at=(0, y, z), mirror_z=bool(i % 2), name=f"stage{i}")
        capture = instance.bus("data")
        if stages:
            launch = stages[-1].bus("y")
            assert launch.signal_dir is not None
            for bit, (src, dst) in enumerate(zip(launch.positions, capture.positions, strict=True)):
                net = f"stage{i}_input_{bit}"
                base = src.offset(launch.signal_dir)
                place_glass_ladder(m, base, launch.signal_dir, dst.y - src.y, net=net)
                m.allow_net_coupling(net, m._nets[src])
                m.allow_net_coupling(net, m._nets[dst])
        stages.append(instance)

        select = instance.bus("sel")
        assert select.signal_dir is not None
        select_pins.extend(select.positions)
        select_directions.extend([select.signal_dir] * select.width)
        fill_pins.append(instance.port_pos("fill"))
        out = instance.bus_positions("y")[0]
        y, z = out.y + 2, out.z

    for name, instance in (("data", stages[0]), ("y", stages[-1])):
        bus = instance.bus(name)
        m.add_bus(name, bus.positions, bus.direction, signal_dir=bus.signal_dir)
    m.add_bus("sel", select_pins, PortDirection.INPUT, signal_dirs=select_directions)
    m.add_bus("fill", fill_pins, PortDirection.INPUT, signal_dir=Direction.WEST)
    return m


__all__ = ["build_dense_barrel_shifter"]
