"""Hold-bypass single-stage primitives for the compact 3D barrel shifter."""

from __future__ import annotations

from circuits.lib.legacy.mux import build_mux2
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _build_zero_gate_slice() -> Module:
    """Build a 1-bit zero-masking slice (``out = a & ~sel``) with identical ports to ``build_mux2``.

    Used for vacated low-order lanes (``i < k``) of left-shift stages so there are zero
    unused ``path_b`` input repeaters or dead-end wires.
    """
    m = Module("zero_gate_slice")
    for x in range(10):
        m.set_block((x, 0, 0), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="path_a")
    for x in (1, 2, 3):
        m.set_block((x, 1, 0), Block.dust(), net="path_a")
    m.set_block((4, 1, 0), Block.repeater(Direction.EAST, delay=1), net="path_a")
    m.set_block(
        (5, 1, 0),
        Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
        net="merge",
    )
    m.set_block((6, 1, 0), Block.repeater(Direction.EAST, delay=1), net="merge")
    m.set_block((7, 1, 0), Block.solid(), net="merge")
    m.set_block((8, 1, 0), Block.repeater(Direction.EAST, delay=1), net="out")
    m.set_block((9, 1, 0), Block.dust(), net="out")

    # Select side block: when sel=1, strongly power SOLID(5,1,2) -> DUST(5,1,1) blocks CompA.
    m.set_block((6, 0, 2), Block.solid(), allow_shared_solid=True)
    m.set_block((6, 1, 2), Block.repeater(Direction.WEST, delay=1), net="sel")
    m.set_block((5, 0, 2), Block.solid(), allow_shared_solid=True)
    m.set_block((5, 1, 2), Block.solid(), net="sel")
    m.set_block((5, 0, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((5, 1, 1), Block.dust(), net="sel")

    m.allow_net_coupling("path_a", "merge")
    m.allow_net_coupling("sel", "merge")
    m.allow_net_coupling("merge", "out")

    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("sel", (6, 1, 2), PortDirection.INPUT, signal_dir=Direction.WEST)
    m.add_port("out", (9, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def _build_shift_bus_mux2(
    width: int,
    *,
    zero_mask_bits: set[int],
    slice_pitch: int = 4,
) -> Module:
    """Build a ``width``-bit shift-stage mux bank using zero-mask slices for constant-0 lanes."""
    m = Module(f"shift_mux_{width}b")
    mux_unit = build_mux2()
    zero_unit = _build_zero_gate_slice()

    a_positions: list[Vec3] = []
    out_positions: list[Vec3] = []

    for i in range(width):
        z0 = i * slice_pitch
        unit = zero_unit if i in zero_mask_bits else mux_unit
        inst = m.place(unit, at=(0, 0, z0), name=f"bit{i}")
        a_positions.append(inst.port_pos("a"))

        out_net = f"out_{i}"
        for x in (10, 11, 12):
            m.set_block((x, 0, z0), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0), Block.dust(), net=out_net)
        m.allow_net_coupling(f"bit{i}.out", out_net)
        out_positions.append(Vec3(12, 1, z0))

        z_sel = z0 + 2
        m.set_block((10, 3, z_sel), Block.solid(), net="sel_spine")
        m.set_block((10, 4, z_sel), Block.dust(), net="sel_spine")
        m.set_block((9, 2, z_sel), Block.solid(), net="sel_spine")
        m.set_block((9, 3, z_sel), Block.dust(), net="sel_spine")
        m.set_block((8, 1, z_sel), Block.solid(), net="sel_spine")
        m.set_block((8, 2, z_sel), Block.dust(), net="sel_spine")
        m.set_block((7, 0, z_sel), Block.solid(), allow_shared_solid=True)
        m.set_block((7, 1, z_sel), Block.dust(), net="sel_spine")
        m.allow_net_coupling("sel_spine", f"bit{i}.sel")

    tap_zs = {i * slice_pitch + 2 for i in range(width)}
    spine_end_z = (width - 1) * slice_pitch + 2
    m.set_block((11, 3, 0), Block.glass())
    m.set_block((11, 4, 0), Block.repeater(Direction.SOUTH, delay=1), net="sel_spine")
    dist = 0
    for z in range(1, spine_end_z + 1):
        if z in tap_zs:
            m.set_block((11, 3, z), Block.solid(), net="sel_spine")
            m.set_block((11, 4, z), Block.dust(), net="sel_spine")
            dist += 1
        elif dist >= 8 and z < spine_end_z:
            m.set_block((11, 3, z), Block.glass())
            m.set_block((11, 4, z), Block.repeater(Direction.SOUTH, delay=1), net="sel_spine")
            dist = 0
        else:
            m.set_block((11, 3, z), Block.glass())
            m.set_block((11, 4, z), Block.dust(), net="sel_spine")
            dist += 1

    m.add_bus("a", a_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("sel", (11, 4, 0), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("out", out_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def _build_compact_shift_stage(
    width: int,
    *,
    k: int,
    left: bool,
    pass_fill: bool,
    slice_pitch: int = 4,
) -> Module:
    """Build a 2-layer hold-bypass shift-by-``k`` stage (height 5: ``y = 0..4``).

    Unlike a generic 3-layer crossbar, unshifted ``hold`` lanes run straight East on
    ``y = 1, z = i * slice_pitch`` without consuming any crossbar columns.
    Only shifted wires lift vertically onto ``y = 4`` bridges via in-lane
    ``REPEATER -> SOLID -> REPEATER`` taps, travel North/South on packed columns
    (``col_pitch = 4``, ``z_gap = 2``), and drop directly onto ``y = 1, z = dst_z``
    (``j * slice_pitch + 2``) into the output mux bank.
    """
    tag = "ls3d" if left else "rs3d"
    m = Module(f"{tag}_stage_{width}b_k{k}")
    z_fill_lane = width * slice_pitch + 3

    # Build shifted-only routes (src_z -> list[dst_z]).
    src_to_dsts: dict[int, list[int]] = {}
    src_to_net: dict[int, str] = {}
    for i in range(width):
        src_z = i * slice_pitch
        net_i = f"d{i}"
        if left:
            if i + k < width:
                src_to_dsts.setdefault(src_z, []).append((i + k) * slice_pitch + 2)
                src_to_net[src_z] = net_i
        else:
            if i >= k:
                src_to_dsts.setdefault(src_z, []).append((i - k) * slice_pitch + 2)
                src_to_net[src_z] = net_i

    if not left:
        for i in range(width - k, width):
            src_to_dsts.setdefault(z_fill_lane, []).append(i * slice_pitch + 2)
        src_to_net[z_fill_lane] = "fill"

    # Left-Edge column packing (col_pitch = 4, z_gap = 2).
    intervals: list[tuple[int, int, int]] = []
    for src_z, dsts in src_to_dsts.items():
        intervals.append((min(src_z, min(dsts)), max(src_z, max(dsts)), src_z))
    intervals.sort(key=lambda item: (item[0], item[1]))

    z_gap = 2
    col_ends: list[int] = []
    src_col_idx: dict[int, int] = {}
    for min_z, max_z, src_z in intervals:
        placed_col: int | None = None
        for cidx, cur_end in enumerate(col_ends):
            if cur_end + z_gap <= min_z:
                col_ends[cidx] = max_z
                placed_col = cidx
                break
        if placed_col is None:
            placed_col = len(col_ends)
            col_ends.append(max_z)
        src_col_idx[src_z] = placed_col

    num_cols = max(1, len(col_ends))
    col_pitch = 4
    x_first_col = 1
    x_exit = x_first_col + (num_cols - 1) * col_pitch + 3  # == 4 * num_cols
    x_mux = x_exit + 1

    # Place shift mux bank (zero-masking slices for left-shift vacated bits 0..k-1).
    zero_bits = set(range(k)) if left else set()
    mux_inst = m.place(
        _build_shift_bus_mux2(width, zero_mask_bits=zero_bits, slice_pitch=slice_pitch),
        at=(x_mux, 0, 0),
        name="mux",
    )
    out_positions = mux_inst.bus_positions("out")
    out_x = out_positions[0].x

    # 1. Straight East hold lanes on y = 1 (with in-lane lift taps at x_col for shifted sources).
    def _place_source_lane(src_z: int, net_name: str, *, continue_east_to: int | None) -> None:
        m.set_block((0, 0, src_z), Block.solid(), allow_shared_solid=True)
        m.set_block((0, 1, src_z), Block.repeater(Direction.EAST, delay=1), net=net_name)

        if src_z not in src_col_idx:
            if continue_east_to is not None and continue_east_to >= 1:
                route_straight(
                    m,
                    (1, 1, src_z),
                    Direction.EAST,
                    continue_east_to - 1,
                    repeater_interval=10,
                    net=net_name,
                )
            return

        x_col = x_first_col + src_col_idx[src_z] * col_pitch
        if x_col > 1:
            if x_col - 2 >= 1:
                route_straight(
                    m,
                    (1, 1, src_z),
                    Direction.EAST,
                    (x_col - 2) - 1,
                    repeater_interval=10,
                    net=net_name,
                )
            m.set_block((x_col - 1, 0, src_z), Block.solid(), allow_shared_solid=True)
            m.set_block(
                (x_col - 1, 1, src_z),
                Block.repeater(Direction.EAST, delay=1),
                net=net_name,
            )

        # In-lane tap block strongly powered by REPEATER(EAST) at x_col - 1
        m.set_block((x_col, 0, src_z), Block.solid(), allow_shared_solid=True)
        m.set_block((x_col, 1, src_z), Block.solid(), net=net_name)

        # Continue straight East on y = 1 when requested (hold path or pass_fill)
        if continue_east_to is not None:
            m.set_block((x_col + 1, 0, src_z), Block.solid(), allow_shared_solid=True)
            m.set_block(
                (x_col + 1, 1, src_z),
                Block.repeater(Direction.EAST, delay=1),
                net=net_name,
            )
            if continue_east_to >= x_col + 2:
                r_cont = route_straight(
                    m,
                    (x_col + 2, 1, src_z),
                    Direction.EAST,
                    continue_east_to - (x_col + 2),
                    repeater_interval=10,
                    net=net_name,
                )
                if r_cont.dust_since_refresh > 4 and continue_east_to - 1 >= x_col + 2:
                    m.set_block(
                        (continue_east_to - 1, 1, src_z),
                        Block.repeater(Direction.EAST, delay=1),
                        net=net_name,
                        allow_overwrite=True,
                    )

        # Vertical lift inside single Z row src_z: (x_col, 2) -> (x_col+1, 3) -> (x_col, 4)
        m.set_block((x_col, 2, src_z), Block.dust(), net=net_name)
        m.set_block((x_col + 1, 2, src_z), Block.glass())
        m.set_block((x_col + 1, 3, src_z), Block.dust(), net=net_name)
        m.set_block((x_col, 3, src_z), Block.glass())
        m.set_block((x_col, 4, src_z), Block.dust(), net=net_name)

    for i in range(width):
        _place_source_lane(i * slice_pitch, f"d{i}", continue_east_to=x_exit)
    if not left:
        _place_source_lane(
            z_fill_lane,
            "fill",
            continue_east_to=out_x if pass_fill else None,
        )

    # 2. Upper-layer N/S spines at y = 4 along x_col + direct Eastward 3-step drops to y = 1.
    def _place_drop(x_col: int, dst_z: int, net_name: str) -> None:
        m.set_block((x_col, 3, dst_z), Block.solid(), net=net_name)
        m.set_block((x_col, 4, dst_z), Block.dust(), net=net_name)
        m.set_block((x_col + 1, 2, dst_z), Block.solid(), net=net_name)
        m.set_block((x_col + 1, 3, dst_z), Block.dust(), net=net_name)
        m.set_block((x_col + 2, 0, dst_z), Block.solid(), allow_shared_solid=True)
        m.set_block((x_col + 2, 1, dst_z), Block.solid(), net=net_name)
        m.set_block((x_col + 2, 2, dst_z), Block.dust(), net=net_name)
        m.set_block((x_col + 3, 0, dst_z), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (x_col + 3, 1, dst_z),
            Block.repeater(Direction.EAST, delay=1),
            net=net_name,
        )
        if x_col + 4 <= x_exit:
            route_straight(
                m,
                (x_col + 4, 1, dst_z),
                Direction.EAST,
                x_exit - (x_col + 4),
                repeater_interval=10,
                net=net_name,
            )

    for src_z, dsts in src_to_dsts.items():
        net_name = src_to_net[src_z]
        x_col = x_first_col + src_col_idx[src_z] * col_pitch
        tap_zs = set(dsts)
        min_z = min(src_z, min(dsts))
        max_z = max(src_z, max(dsts))

        if min_z < src_z:
            dist = 2  # power 13 at (x_col, 4, src_z)
            for z in range(src_z - 1, min_z - 1, -1):
                if z in tap_zs:
                    _place_drop(x_col, z, net_name)
                    dist += 1
                elif dist >= 8 and z > min_z:
                    m.set_block((x_col, 3, z), Block.glass())
                    m.set_block((x_col, 4, z), Block.repeater(Direction.NORTH, delay=1), net=net_name)
                    dist = 0
                else:
                    m.set_block((x_col, 3, z), Block.glass())
                    m.set_block((x_col, 4, z), Block.dust(), net=net_name)
                    dist += 1

        if max_z > src_z:
            dist = 2
            for z in range(src_z + 1, max_z + 1):
                if z in tap_zs:
                    _place_drop(x_col, z, net_name)
                    dist += 1
                elif dist >= 8 and z < max_z:
                    m.set_block((x_col, 3, z), Block.glass())
                    m.set_block((x_col, 4, z), Block.repeater(Direction.SOUTH, delay=1), net=net_name)
                    dist = 0
                else:
                    m.set_block((x_col, 3, z), Block.glass())
                    m.set_block((x_col, 4, z), Block.dust(), net=net_name)
                    dist += 1

    # Net couplings into mux inputs
    for i in range(width):
        m.allow_net_coupling(f"d{i}", f"mux.bit{i}.path_a")
        if left:
            if i >= k:
                m.allow_net_coupling(f"d{i - k}", f"mux.bit{i}.path_b")
        else:
            src_b = f"d{i + k}" if (i + k) < width else "fill"
            m.allow_net_coupling(src_b, f"mux.bit{i}.path_b")

    m.add_bus(
        "a",
        [Vec3(0, 1, i * slice_pitch) for i in range(width)],
        PortDirection.INPUT,
        signal_dir=Direction.EAST,
    )
    m.add_port("sel", mux_inst.port_pos("sel"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("out", out_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    if not left:
        m.add_port("fill_in", Vec3(0, 1, z_fill_lane), PortDirection.INPUT, signal_dir=Direction.EAST)
        if pass_fill:
            m.add_port(
                "fill_out",
                Vec3(out_x, 1, z_fill_lane),
                PortDirection.OUTPUT,
                signal_dir=Direction.EAST,
            )
    return m
