"""Stackable 4-block-tall partial address decoder slice for 3D multi-deck ROM/RAM/RF."""

from __future__ import annotations

from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3


def build_decoder_slice(
    addr_bits: int,
    row_values: list[int] | tuple[int, ...],
    *,
    row_pitch: int = 4,
    use_glass_floor: bool = True,
    active_low: bool = False,
) -> Module:
    """Build a 4-block-tall (``y = -1..2``) decoder emitting only ``row_values``.

    Zero-gap vertically stackable at ``y_step = 4`` when ``use_glass_floor=True``.
    - ``addr`` inputs on North face (``y = 2``, ``z = 0``, ``x = 6 * k``, ``signal_dir=SOUTH``).
    - ``out`` outputs on East face (``y = 0``, ``z = 6 + idx * row_pitch``, ``signal_dir=EAST``).
    - When ``active_low=True``, skips the output inverter torch and emits ``0`` on the
      selected row and ``15`` on all unselected rows (ideal for Hex comparator gating).
    """
    if addr_bits < 1:
        raise ValueError("addr_bits must be at least 1")
    if row_pitch < 3:
        raise ValueError("row_pitch must be at least 3")
    if not row_values:
        raise ValueError("row_values cannot be empty")

    num_rows = len(row_values)
    m = Module(f"dec_slice_{addr_bits}b_{num_rows}r")
    matrix_start_z = 6
    last_row_z = matrix_start_z + (num_rows - 1) * row_pitch
    row_end_x = addr_bits * 6
    floor_blk = Block.glass() if use_glass_floor else Block.solid()

    addr_positions: list[Vec3] = []
    for k in range(addr_bits):
        x_true = 6 * k
        x_inv = 6 * k + 3
        t_net = f"addr_t_{k}"
        n_net = f"addr_n_{k}"

        m.fill((x_true, 1, 0), (x_inv, 1, 5), Block.solid(), allow_shared_solid=True)
        m.set_block((x_true, 2, 0), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
        m.set_block((x_true, 2, 1), Block.solid(), net=t_net)
        m.set_block((x_true, 2, 2), Block.dust(), net=t_net)
        m.set_block((x_true, 2, 3), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
        m.set_block((x_true, 2, 4), Block.dust(), net=t_net)
        m.set_block((x_true, 2, 5), Block.dust(), net=t_net)

        m.set_block((x_true + 1, 2, 1), Block.dust(), net=t_net)
        m.set_block((x_true + 2, 2, 1), Block.dust(), net=t_net)
        m.set_block((x_inv, 2, 1), Block.target(), net=t_net)
        m.set_block((x_inv, 2, 2), Block.torch(Direction.NORTH), net=n_net)
        m.set_block((x_inv, 2, 3), Block.dust(), net=n_net)
        m.set_block((x_inv, 2, 4), Block.dust(), net=n_net)
        m.set_block((x_inv, 2, 5), Block.dust(), net=n_net)
        addr_positions.append(Vec3(x_true, 2, 0))

        for rail_x, rail_net in ((x_true, t_net), (x_inv, n_net)):
            dist = 3
            for z in range(matrix_start_z, last_row_z + 1):
                m.set_block((rail_x, 1, z), Block.solid(), net=rail_net)
                is_gap = (z - matrix_start_z) % row_pitch == (row_pitch - 1)
                if is_gap and dist >= 9 and z < last_row_z:
                    m.set_block(
                        (rail_x, 2, z),
                        Block.repeater(Direction.SOUTH, delay=1),
                        net=rail_net,
                    )
                    dist = 0
                else:
                    m.set_block((rail_x, 2, z), Block.dust(), net=rail_net)
                    dist += 1

    out_positions: list[Vec3] = []
    for idx, row_val in enumerate(row_values):
        z_row = matrix_start_z + idx * row_pitch
        row_net = f"row_{idx}"
        out_net = f"out_{idx}"

        dist = 0
        for x in range(row_end_x):
            m.set_block((x, -1, z_row), floor_blk, allow_shared_solid=True)
            if x % 6 == 5 and dist >= 10 and x < row_end_x - 1:
                m.set_block(
                    (x, 0, z_row),
                    Block.repeater(Direction.EAST, delay=1),
                    net=row_net,
                )
                dist = 0
            else:
                m.set_block((x, 0, z_row), Block.dust(), net=row_net)
                dist += 1

        for k in range(addr_bits):
            bit_val = (row_val >> k) & 1
            rail_x = (6 * k) if bit_val == 1 else (6 * k + 3)
            m.set_block(
                (rail_x + 1, 1, z_row),
                Block.torch(Direction.WEST),
                net=row_net,
            )

        if active_low:
            m.set_block((row_end_x, -1, z_row), floor_blk, allow_shared_solid=True)
            m.set_block(
                (row_end_x, 0, z_row),
                Block.repeater(Direction.EAST, delay=1),
                net=row_net,
            )
            out_positions.append(Vec3(row_end_x, 0, z_row))
        else:
            for x in range(row_end_x, row_end_x + 3):
                m.set_block((x, -1, z_row), floor_blk, allow_shared_solid=True)
            m.set_block((row_end_x, 0, z_row), Block.target(), net=row_net)
            m.set_block((row_end_x + 1, 0, z_row), Block.torch(Direction.WEST), net=out_net)
            m.set_block((row_end_x + 2, 0, z_row), Block.dust(), net=out_net)
            out_positions.append(Vec3(row_end_x + 2, 0, z_row))

    m.add_bus("addr", addr_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("out", out_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
