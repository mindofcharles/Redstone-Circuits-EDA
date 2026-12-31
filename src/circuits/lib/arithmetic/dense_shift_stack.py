"""Compact eight-bit shift stack and result collector for the dense ALU."""

from __future__ import annotations

from circuits.lib.common.gates import build_not_gate
from circuits.lib.mux.dense_mux import build_dense_mux
from rsceda.eda.macro_router import MacroPin
from rsceda.hdl.module import Bus, Module, PlacedInstance, PortDirection
from rsceda.hdl.routing import place_glass_ladder, place_rising_trace
from rsceda.sim.types import Block, Direction, Vec3


def _place_repeater(m: Module, pos: Vec3, facing: Direction, net: str) -> None:
    m.set_block(pos.down(), Block.glass())
    m.set_block(pos, Block.repeater(facing), net=net)


def _join_shift_stage(m: Module, launch: Bus, stage: PlacedInstance, distance: int) -> None:
    forward = launch.signal_dir
    assert forward is not None
    bypass = stage.bus_positions("a")
    right = stage.bus_positions("b")
    left = stage.bus_positions("c")
    if distance == 2:
        right_tracks, left_tracks = (3, 4), (6, 7)
        runs = (1,) * 6
    else:
        right_tracks, left_tracks = (3, 5), (7, 9)
        runs = (2, 2, 2, 3, 1, 2)

    for bit, source in enumerate(launch.positions):
        def local(x: int, y: int, z: int) -> Vec3:
            return Vec3(x, source.y + y, source.z + z * forward.dz)

        net = f"{stage.name}_from{bit}"
        taps = [(1, bypass[bit])]
        if bit >= distance:
            taps.append((right_tracks[bit % 2], right[bit - distance]))
        if bit + distance < len(launch.positions):
            taps.append((left_tracks[bit % 2], left[bit + distance]))

        # A buffered row feeds conductive taps below the separate bypass
        # and shift tracks. Alternating bits use different shift planes.
        row = {z: Block.dust() for z in range(1, taps[-1][0] + 1)}
        row[1] = Block.solid()
        for plane, _ in taps[1:]:
            row[plane - 1] = Block.repeater(forward)
            row[plane] = Block.solid()
            if plane + 1 in row:
                row[plane + 1] = Block.repeater(forward)
        for z, block in row.items():
            pos = local(source.x, 0, z)
            m.set_block(pos.down(), Block.glass())
            m.set_block(pos, block, net=net)
        m.allow_net_coupling(net, m._nets[source])

        for plane, sink in taps:
            x, y = source.x, 1
            path = [local(x, y, plane)]
            if plane == 1:
                path.extend(local(x, height, z) for height, z in ((2, 0), (3, -1), (4, 0), (5, -1)))
            else:
                direction = 1 if sink.x > source.x else -1
                for run in runs:
                    x += direction
                    y += 1
                    path.append(local(x, y, plane))
                    for _ in range(run - 1):
                        x += direction
                        path.append(local(x, y, plane))
                for z in range(plane - 1, -2, -1):
                    y += y < sink.y - source.y
                    path.append(local(x, y, z))
            assert path[-1] == sink.offset(forward)
            place_rising_trace(m, path, net=net)
            m.allow_net_coupling(net, m._nets[sink])


def _return_to_south(m: Module, bus: Bus) -> Bus:
    outputs = []
    for bit, pos in enumerate(bus.positions):
        net = f"turned{bit}"
        inner = 1 if bit % 2 == 0 else -1
        path = [pos.add(offset) for offset in ((0, 0, -1), (inner, 1, -1), (0, 2, -1))]
        path.extend(Vec3(pos.x, pos.y + 2, z) for z in range(pos.z, 5))
        place_rising_trace(m, path, net=net)
        out = Vec3(pos.x, pos.y + 2, 5)
        _place_repeater(m, out, Direction.SOUTH, net)
        m.allow_net_coupling(m._nets[pos], net)
        outputs.append(out)
    return Bus("turned", tuple(outputs), PortDirection.OUTPUT, Direction.SOUTH)


def build_folded_shift_stack() -> Module:
    """Stack the shift-by-one, shift-by-two, and shift-by-four selector rows.

    The first row exposes its bypass, right, and left inputs. The later
    rows have fixed interstage wiring and expose the vacated right-shift
    inputs for sign fill. Select code 3 on the final row disables its output.
    """
    mux = build_dense_mux(3, 8)
    m = Module("fixed_shifter_8")
    first = m.place(mux, name="sh0")
    second = m.place(mux, at=(0, 11, 4), mirror_z=True, name="sh1")
    last = m.place(build_dense_mux(3, 8, strict_select=True), at=(0, 24, 4), mirror_z=True, name="sh2")
    _join_shift_stage(m, first.bus("y"), second, 2)
    _join_shift_stage(m, _return_to_south(m, second.bus("y")), last, 4)
    for name, inst in (("a", first), ("b", first), ("c", first), ("y", last)):
        bus = inst.bus(name)
        m.add_bus(name, bus.positions, bus.direction, signal_dir=bus.signal_dir)
    for distance, inst in ((1, first), (2, second), (4, last)):
        select = inst.bus("sel")
        m.add_bus(f"sel{distance}", select.positions, select.direction, signal_dir=select.signal_dir)
        if distance > 1:
            fill = inst.bus("b")
            m.add_bus(f"fill{distance}", fill.positions[-distance:], fill.direction, signal_dir=fill.signal_dir)
    return m


def place_operand_face(
    m: Module, columns: tuple[Vec3, ...], *, forward_along_z: bool = False,
) -> tuple[list[MacroPin], list[MacroPin], list[MacroPin]]:
    """Buffer a register-file read row into the ALU and back out toward OUT."""
    inputs, drives, forwards = [], [], []
    for bit, column in enumerate(columns):
        net = f"ext_a_{bit}"
        entry = Vec3(column.x, 21, -1)
        junction = entry.offset(Direction.SOUTH)
        drive = junction.offset(Direction.SOUTH)
        _place_repeater(m, entry, Direction.SOUTH, net)
        m.set_block(junction, Block.solid(), net=net)
        _place_repeater(m, drive, Direction.SOUTH, net)

        side = Direction.SOUTH if forward_along_z else (Direction.EAST if bit % 2 == 0 else Direction.WEST)
        head = place_glass_ladder(m, junction.up(), side, 2, net=net)
        forward = head.offset(Direction.NORTH)
        _place_repeater(m, forward, Direction.NORTH, net)
        inputs.append(MacroPin(entry, Direction.SOUTH, net))
        drives.append(MacroPin(drive, Direction.SOUTH, net))
        forwards.append(MacroPin(forward, Direction.NORTH, net))
    return inputs, drives, forwards


def place_shift_disable(m: Module, pins: list[MacroPin]) -> tuple[list[MacroPin], MacroPin]:
    """Set both final select bits when the operation uses the arithmetic core."""
    left, right = pins
    facing = left.signal_dir
    back = facing.opposite
    y = left.pos.y
    z = left.pos.offset(back).z
    x0, x1 = left.pos.x - 2, right.pos.x + 2
    rail_z = z + 2 * back.dz
    enable_net = "disable_tap"
    for x in range(x0, x1 + 1):
        pos = Vec3(x, y + 2, rail_z)
        support = Block.solid() if x in (x0, x1) else Block.glass()
        m.set_block(pos.down(), support, net=enable_net)
        m.set_block(pos, Block.dust(), net=enable_net)
    for x in (x0, x1):
        mid = Vec3(x, y + 1, z + back.dz)
        bottom = Vec3(x, y, z)
        m.set_block(mid.down(), Block.solid(), net=enable_net)
        m.set_block(mid, Block.dust(), net=enable_net)
        m.set_block(bottom.down(), Block.glass())
        m.set_block(bottom, Block.dust(), net=enable_net)
    start = Vec3(x0 - 1, y + 2, rail_z)
    _place_repeater(m, start, Direction.EAST, enable_net)
    origin = start.offset(Direction.WEST).offset(back, 3).down()
    rotation = 3 if facing is Direction.NORTH else 1
    inverter = m.place(build_not_gate(), at=origin, rot_cw=rotation, name="shift_disable")
    m.allow_net_coupling(enable_net, "shift_disable.out")

    inputs = []
    for i, (pin, side) in enumerate(zip(pins, (Direction.EAST, Direction.WEST), strict=True)):
        net = f"shift_select_{i}"
        junction = pin.pos.offset(back)
        entry = junction.offset(back)
        m.set_block(junction, Block.solid(), net=net)
        # A repeater on each branch keeps either stage select from driving
        # the shared disable line or the other select input.
        _place_repeater(m, junction.offset(side.opposite), side, enable_net)
        _place_repeater(m, entry, facing, net)
        m.allow_net_coupling(net, enable_net)
        m.allow_net_coupling(net, pin.cell_net)
        inputs.append(MacroPin(entry, facing, net))
    return inputs, MacroPin.from_port(inverter, "in", m)


def place_result_merge(
    m: Module, sources: list[MacroPin]
) -> tuple[list[MacroPin], list[MacroPin], list[MacroPin]]:
    """Join mutually exclusive arithmetic and shift results in matched lanes."""
    inputs, outputs, flags = [], [], []
    for bit, pin in enumerate(sources):
        net = f"merged_{bit}"
        forward = pin.signal_dir
        side = 1 if bit % 2 == 0 else -1
        junction = pin.pos.offset(forward)
        m.set_block(junction.down(), Block.solid())
        path = [junction.add((side * (height % 2), height, 0)) for height in range(5)]
        path += [
            junction.up(5).offset(forward),
            junction.up(6).offset(forward).add((side, 0, 0)),
            junction.up(7).offset(forward, 2).add((side, 0, 0)),
            junction.up(7).offset(forward, 2),
        ]
        place_rising_trace(m, path, net=net)
        entry = junction.offset(forward)
        output = path[-1].offset(forward)
        _place_repeater(m, entry, forward.opposite, net)
        _place_repeater(m, output, forward, net)
        m.allow_net_coupling(net, pin.cell_net)
        inputs.append(MacroPin(entry, forward.opposite, net))
        outputs.append(MacroPin(output, forward, net))
        # The south-facing takeoff feeds the zero detector along its own row.
        flag = junction.up(4).offset(forward.opposite)
        _place_repeater(m, flag, forward.opposite, net)
        flags.append(MacroPin(flag, forward.opposite, net))
    return inputs, outputs, flags
