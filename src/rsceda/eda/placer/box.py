"""Initial 3D bounding-box volume estimation using Rent's-rule scaling."""

from __future__ import annotations

import math

from rsceda.eda.netlist import Netlist
from rsceda.eda.stdcell import StdCellLibrary


def estimate_compact_box(
    netlist: Netlist,
    lib: StdCellLibrary,
    *,
    io_layout: str = "free_6face",
    density_scale: float = 1.0,
) -> tuple[int, int, int]:
    """Estimate a tight initial 3D bounding box ``(W, H, D)`` from netlist cell volume."""
    total_cell_vol = sum(lib.get(inst.cell_type).volume for inst in netlist.instances.values())
    total_cell_blocks = sum(lib.get(inst.cell_type).block_count for inst in netlist.instances.values())
    max_cx = max((lib.get(inst.cell_type).size.x for inst in netlist.instances.values()), default=4)
    max_cy = max((lib.get(inst.cell_type).size.y for inst in netlist.instances.values()), default=2)
    max_cz = max((lib.get(inst.cell_type).size.z for inst in netlist.instances.values()), default=2)

    levels = netlist.topological_levels(lib)
    num_in = sum(netlist.inputs.values())
    num_out = sum(netlist.outputs.values())
    max_io = max(num_in, num_out, 1)
    n_cells = max(1, len(netlist.instances))

    if io_layout in ("free_6face", "free_4face"):
        rent_factor = 1.75 * ((max(4.0, float(n_cells)) / 4.0) ** 0.30)
        target_vol = max(200.0, max(total_cell_vol * rent_factor, total_cell_blocks * 2.75) * density_scale)

        min_w = max(max_cx + 2, 8)
        min_d = max(max_cz + 2, 5)
        min_h = max(max_cy * 2 if max_cy == 3 and n_cells >= 2 else max_cy, 4)
        if n_cells >= 10:
            min_h = max(min_h, 6)
        if n_cells >= 20:
            min_h = max(min_h, 9 if max_cy == 3 else 8)
        if max_cy != 3 and min_h % 2 != 0:
            min_h += 1

        w, h, d = min_w, min_h, min_d
        while w * h * d < target_vol:
            if h * 1.4 <= d and h * 1.65 <= w:
                h += 1 if max_cy == 3 else 2
            elif d * 1.25 <= w:
                d += 1
            elif h * 1.5 <= w:
                h += 1 if max_cy == 3 else 2
            else:
                w += 1
        return w, h, d

    rent_factor = 2.5 * ((max(4.0, float(n_cells)) / 4.0) ** 0.35)
    target_vol = max(350.0, total_cell_vol * rent_factor * density_scale)

    max_level_cx: dict[int, int] = {}
    for iname, lv in levels.items():
        cx = lib.get(netlist.instances[iname].cell_type).size.x
        if cx > max_level_cx.get(lv, 0):
            max_level_cx[lv] = cx
    effective_stages = sorted(max_level_cx.keys())[:6]
    stage_x_sum = sum(max_level_cx[lv] for lv in effective_stages)
    inter_stage_gap = max(0, len(effective_stages) - 1) * (2 if n_cells >= 12 else 1)

    max_in_fo = max(
        (len(netlist.nets[netlist.input_nets[(pn, b)]].sinks) for pn, bw in netlist.inputs.items() for b in range(bw)),
        default=1,
    )
    m_w = 2 if (num_in <= 3 and max_in_fo <= 1) else (3 if num_in <= 3 else (4 if num_in <= 9 else 5))
    m_e = 2 if num_out <= 3 else (4 if num_out <= 5 else 5)
    w_cap = 32 if n_cells <= 16 else 40
    min_w = max(max_cx + m_w + m_e, min(stage_x_sum + inter_stage_gap + m_w + m_e, w_cap))
    if io_layout == "planar":
        min_d = max(max_cz + 2, max_io * 2 + 1)
        min_h = max(max_cy + 4, 6)
    else:
        max_bus = max(list(netlist.inputs.values()) + list(netlist.outputs.values()) + [2])
        min_d = max(max_cz + 2, min(max_bus * 2 + 1, 17))
        io_rows = max(len(netlist.inputs), len(netlist.outputs), math.ceil(max_io / max(1, (min_d + 1) // 2)))
        if n_cells <= 4:
            min_h = max(max_cy, io_rows * 2)
        elif n_cells >= 12:
            min_h = max(max_cy + 6, io_rows * 2 + 2)
        else:
            min_h = max(max_cy + 4, io_rows * 2 + 2)

    w, h, d = min_w, min_h, min_d
    if h % 2 != 0:
        h += 1
    while w * h * d < target_vol:
        if h * 1.4 <= d and h * 2.5 <= w:
            h += 2
        elif d * 1.8 <= w:
            d += 1
        elif h * 2.2 <= w:
            h += 2
        else:
            w += 2
    return w, h, d
