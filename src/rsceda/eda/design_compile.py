"""Compilation pipeline for mixed HDL ``Design`` objects: cell synthesis, placement, and routing."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import TYPE_CHECKING

from rsceda.eda.compiler import CompileResult, compile_netlist_3d
from rsceda.eda.config import CellFlowConfig, MacroFlowConfig, PlaceConfig
from rsceda.eda.design_types import DesignCompileResult, MacroPinRef, _DesignCell
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_placer import (
    MacroConnection,
    MacroPlacementConstraint,
    MacroSpec,
    place_macros_3d,
)
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.eda.netlist import Netlist
from rsceda.eda.stdcell import StdCellLibrary
from rsceda.hdl.keepout import horizontal_lever_keepout, output_lamp_keepout
from rsceda.hdl.module import Module, PlacedInstance, PortDirection
from rsceda.sim.types import Block, BlockType, Direction, Vec3

if TYPE_CHECKING:
    from rsceda.eda.design import Design


def _default_cell_flow() -> CellFlowConfig:
    return CellFlowConfig(
        place=PlaceConfig(io_layout="free_4face", sa_steps=500),
        optimize_glass=False,
    )


def _panel_coords(count: int, *, x: int, lo_z: int, hi_z: int) -> list[Vec3]:
    """Allocate clean ``z_pitch=2, y_pitch=3`` boundary panel coordinates."""
    span_z = max(hi_z - lo_z, 10)
    cols = max(1, span_z // 2 + 1)
    coords: list[Vec3] = []
    for i in range(count):
        row = i // cols
        col = i % cols
        coords.append(Vec3(x, 1 + 3 * row, lo_z + 2 * col))
    return coords


def _macro_pin_local(mod: Module, ref: MacroPinRef) -> Vec3:
    if ref.bit_index is None:
        return mod.ports[ref.terminal_name].pos
    return mod.buses[ref.terminal_name].bit(ref.bit_index)


def _placed_macro_pin(inst: PlacedInstance, ref: MacroPinRef, parent: Module) -> MacroPin:
    if ref.bit_index is None:
        return MacroPin.from_port(inst, ref.terminal_name, parent)
    return MacroPin.from_bus(inst, ref.terminal_name, parent)[ref.bit_index]


def _cluster_cells(
    design: Design,
) -> list[tuple[str, list[_DesignCell], MacroPlacementConstraint]]:
    if not design._cells:
        return []
    clusters: list[tuple[str, list[_DesignCell], MacroPlacementConstraint]] = []
    grouped: dict[str, list[_DesignCell]] = {}
    ungrouped: dict[str, _DesignCell] = {}
    for cell in design._cells.values():
        if cell.group is not None:
            grouped.setdefault(cell.group, []).append(cell)
        else:
            ungrouped[cell.name] = cell

    for gname in sorted(grouped):
        c_list = sorted(grouped[gname], key=lambda c: c.name)
        mname = f"grp_{gname}"
        if mname in design._macros:
            mname = f"cellgrp_{gname}"
        clusters.append(
            (mname, c_list, design._group_constraints.get(gname, MacroPlacementConstraint()))
        )

    if ungrouped:
        net_to_cells: dict[str, list[str]] = {}
        for cname, cell in ungrouped.items():
            for n in (*cell.inputs.values(), *cell.outputs.values()):
                net_to_cells.setdefault(n, []).append(cname)
        visited: set[str] = set()
        for start in sorted(ungrouped):
            if start in visited:
                continue
            comp: list[str] = []
            q: deque[str] = deque([start])
            visited.add(start)
            while q:
                cur = q.popleft()
                comp.append(cur)
                cobj = ungrouped[cur]
                for n in (*cobj.inputs.values(), *cobj.outputs.values()):
                    if not n.startswith("c:"):
                        continue
                    for nbr in net_to_cells.get(n, ()):
                        if nbr not in visited:
                            visited.add(nbr)
                            q.append(nbr)
            comp.sort()
            mname = f"logic_{comp[0]}"
            if mname in design._macros:
                mname = f"celllogic_{comp[0]}"
            clusters.append(
                (mname, [ungrouped[n] for n in comp], MacroPlacementConstraint())
            )
    return clusters


def _synthesize_clusters(
    design: Design,
    *,
    lib: StdCellLibrary | None,
    cell_cfg: CellFlowConfig,
    macro_specs: dict[str, MacroSpec],
    macro_sinks: dict[MacroPinRef, str],
    macro_outputs: dict[str, MacroPinRef],
) -> dict[str, CompileResult]:
    clusters = _cluster_cells(design)
    if not clusters:
        return {}
    if lib is None:
        raise ValueError(
            "Design contains standard-cell gates; pass stdcell_lib to Design() or compile()"
        )

    all_external_consumers: set[str] = set(macro_sinks.values())
    for _, out_nets in design._outputs.values():
        all_external_consumers.update(out_nets)
    cell_cluster_of: dict[str, str] = {
        c.name: cl_name for cl_name, cl_cells, _ in clusters for c in cl_cells
    }
    for cl_name, cl_cells, _ in clusters:
        for c in cl_cells:
            for net in c.inputs.values():
                if net.startswith("c:"):
                    src_cell = net[2:].split(".", 1)[0]
                    if cell_cluster_of.get(src_cell) != cl_name:
                        all_external_consumers.add(net)

    synthesized: dict[str, CompileResult] = {}
    for cl_name, cl_cells, cl_constraint in clusters:
        nl = Netlist(cl_name)
        internal_outputs = {net for c in cl_cells for net in c.outputs.values()}
        ext_inputs = sorted(
            {net for c in cl_cells for net in c.inputs.values() if net not in internal_outputs}
        )
        net_to_local: dict[str, str] = {}
        in_port_nets: list[tuple[str, str]] = []
        for idx_i, ext_net in enumerate(ext_inputs):
            pname = f"i{idx_i}"
            [local_n] = nl.add_input(pname, 1)
            net_to_local[ext_net] = local_n
            in_port_nets.append((pname, ext_net))

        pending_cells = list(cl_cells)
        while pending_cells:
            next_pending: list[_DesignCell] = []
            progressed = False
            for c in pending_cells:
                if all(n in net_to_local for n in c.inputs.values()):
                    out_map = nl.add_cell(
                        c.cell_type,
                        inputs={p: net_to_local[n] for p, n in c.inputs.items()},
                        outputs=tuple(c.outputs.keys()),
                        name=c.name,
                    )
                    for p, design_net in c.outputs.items():
                        net_to_local[design_net] = out_map[p]
                    progressed = True
                else:
                    next_pending.append(c)
            if not progressed:
                for c in next_pending:
                    for p, design_net in c.outputs.items():
                        net_to_local.setdefault(design_net, f"{c.name}_{p}")
                for c in next_pending:
                    out_map = nl.add_cell(
                        c.cell_type,
                        inputs={p: net_to_local[n] for p, n in c.inputs.items()},
                        outputs=tuple(c.outputs.keys()),
                        name=c.name,
                    )
                    for p, design_net in c.outputs.items():
                        net_to_local[design_net] = out_map[p]
                break
            pending_cells = next_pending

        ext_outputs = sorted(net for net in internal_outputs if net in all_external_consumers)
        out_port_nets: list[tuple[str, str]] = []
        for idx_o, design_net in enumerate(ext_outputs):
            pname = f"o{idx_o}"
            nl.add_output(pname, net_to_local[design_net])
            out_port_nets.append((pname, design_net))
        if not out_port_nets:
            continue

        c_res = compile_netlist_3d(nl, lib, config=cell_cfg)
        synthesized[cl_name] = c_res
        macro_specs[cl_name] = MacroSpec(name=cl_name, module=c_res.module, constraint=cl_constraint)
        for pname, ext_net in in_port_nets:
            macro_sinks[MacroPinRef(cl_name, pname, None, PortDirection.INPUT)] = ext_net
        for pname, design_net in out_port_nets:
            macro_outputs[design_net] = MacroPinRef(cl_name, pname, None, PortDirection.OUTPUT)

    return synthesized


def _protect_unconnected_inputs(
    parent: Module,
    instances: dict[str, PlacedInstance],
    connected_inputs: set[MacroPinRef],
    keepout: set[Vec3],
) -> None:
    for mname, inst in instances.items():
        for pname, port in inst.ports.items():
            if port.direction is PortDirection.INPUT and port.signal_dir is not None:
                ref = MacroPinRef(mname, pname, None, PortDirection.INPUT)
                if ref not in connected_inputs:
                    throat = port.pos.offset(port.signal_dir.opposite)
                    if parent.get_block(throat).kind is BlockType.AIR:
                        keepout.add(throat)
        for bname, bus in inst.buses.items():
            if bus.direction is PortDirection.INPUT:
                for idx_b, pos in enumerate(bus.positions):
                    ref = MacroPinRef(mname, bname, idx_b, PortDirection.INPUT)
                    sdir = bus.bit_signal_dir(idx_b)
                    if ref not in connected_inputs and sdir is not None:
                        throat = pos.offset(sdir.opposite)
                        if parent.get_block(throat).kind is BlockType.AIR:
                            keepout.add(throat)


def compile_design(
    design: Design,
    *,
    flow: MacroFlowConfig | None = None,
    cell_flow: CellFlowConfig | None = None,
    stdcell_lib: StdCellLibrary | None = None,
) -> DesignCompileResult:
    """Compile a mixed HDL ``Design`` into a verified 3D Redstone ``Module``."""
    flow_cfg = MacroFlowConfig.auto_dense() if flow is None else flow
    eff_cell_cfg = _default_cell_flow() if cell_flow is None else cell_flow
    lib = stdcell_lib if stdcell_lib is not None else design.stdcell_lib

    macro_specs: dict[str, MacroSpec] = dict(design._macros)
    macro_sinks: dict[MacroPinRef, str] = dict(design._macro_sinks)
    macro_outputs: dict[str, MacroPinRef] = dict(design._macro_output_nets)
    synthesized_cells = _synthesize_clusters(
        design,
        lib=lib,
        cell_cfg=eff_cell_cfg,
        macro_specs=macro_specs,
        macro_sinks=macro_sinks,
        macro_outputs=macro_outputs,
    )

    connections: list[MacroConnection] = []
    io_affinity: dict[str, list[float]] = {n: [0.0, 0.0] for n in macro_specs}
    for sink_ref, net in macro_sinks.items():
        if net.startswith("in:"):
            io_affinity[sink_ref.macro_name][0] += 1.0
        elif net in macro_outputs:
            drv_ref = macro_outputs[net]
            connections.append(
                MacroConnection(
                    src_macro=drv_ref.macro_name,
                    dst_macro=sink_ref.macro_name,
                    weight=1.0,
                    src_pin_local=_macro_pin_local(macro_specs[drv_ref.macro_name].module, drv_ref),
                    dst_pin_local=_macro_pin_local(macro_specs[sink_ref.macro_name].module, sink_ref),
                )
            )
    for _, out_nets in design._outputs.values():
        for net in out_nets:
            if net in macro_outputs:
                io_affinity[macro_outputs[net].macro_name][1] += 1.0

    placement = place_macros_3d(
        design.name,
        list(macro_specs.values()),
        connections,
        mode=flow_cfg.placer,
        gap=flow_cfg.macro_gap,
        io_affinity={k: (v[0], v[1]) for k, v in io_affinity.items()},
    )
    parent = placement.module
    lo, hi = placement.bounds or (Vec3(0, 1, 0), Vec3(0, 1, 0))

    const0_needs_driver = any(
        net == "const:0" for _, out_nets in design._outputs.values() for net in out_nets
    ) or any(
        net == "const:0" and ref.macro_name in synthesized_cells
        for ref, net in macro_sinks.items()
    )
    const1_needs_driver = any(net == "const:1" for net in macro_sinks.values()) or any(
        net == "const:1" for _, out_nets in design._outputs.values() for net in out_nets
    )

    in_entries = [
        (pname, net) for pname, (_, nets) in design._inputs.items() for net in nets
    ]
    extra_sources = [c for c, needed in (("const:1", const1_needs_driver), ("const:0", const0_needs_driver)) if needed]

    west_slots = _panel_coords(len(in_entries) + len(extra_sources), x=lo.x - 5, lo_z=lo.z, hi_z=hi.z)
    drivers: dict[str, MacroPin] = {}
    keepout: set[Vec3] = set()
    input_pin_positions: dict[str, list[Vec3]] = {p: [] for p in design._inputs}

    slot_idx = 0
    for pname, net in in_entries:
        pos = west_slots[slot_idx]
        slot_idx += 1
        pin_net = f"ext_{net}"
        parent.set_block(pos.down(), Block.glass())
        parent.set_block(pos, Block.repeater(Direction.EAST, delay=1), net=pin_net)
        drivers[net] = MacroPin(pos=pos, signal_dir=Direction.EAST, cell_net=pin_net)
        input_pin_positions[pname].append(pos)
        keepout.update(horizontal_lever_keepout(pos, Direction.EAST))

    for cnet in extra_sources:
        pos = west_slots[slot_idx]
        slot_idx += 1
        pin_net = f"ext_{cnet}"
        parent.set_block(pos.down(), Block.glass())
        parent.set_block(pos, Block.repeater(Direction.EAST, delay=1), net=pin_net)
        if cnet == "const:1":
            rb_pos = pos.offset(Direction.WEST)
            parent.set_block(rb_pos, Block.redstone_block(), net="ext_const1_src")
            parent.allow_net_coupling("ext_const1_src", pin_net)
        drivers[cnet] = MacroPin(pos=pos, signal_dir=Direction.EAST, cell_net=pin_net)
        keepout.update(horizontal_lever_keepout(pos, Direction.EAST))

    out_entries = [
        (pname, net) for pname, (_, nets) in design._outputs.items() for net in nets
    ]
    east_slots = _panel_coords(len(out_entries), x=hi.x + 5, lo_z=lo.z, hi_z=hi.z)
    output_pin_positions: dict[str, list[Vec3]] = {p: [] for p in design._outputs}
    sinks_by_net: dict[str, list[MacroPin]] = {}

    for slot_i, (pname, net) in enumerate(out_entries):
        pos = east_slots[slot_i]
        pin_net = f"ext_out_{pname}_{slot_i}"
        parent.set_block(pos.down(), Block.glass())
        parent.set_block(pos, Block.repeater(Direction.EAST, delay=1), net=pin_net)
        sinks_by_net.setdefault(net, []).append(
            MacroPin(pos=pos, signal_dir=Direction.EAST, cell_net=pin_net)
        )
        output_pin_positions[pname].append(pos)
        keepout.update(output_lamp_keepout(pos, Direction.EAST, depth=2))

    for net, drv_ref in macro_outputs.items():
        drivers[net] = _placed_macro_pin(placement.instances[drv_ref.macro_name], drv_ref, parent)

    connected_inputs: set[MacroPinRef] = set()
    for sink_ref, net in macro_sinks.items():
        connected_inputs.add(sink_ref)
        pin = _placed_macro_pin(placement.instances[sink_ref.macro_name], sink_ref, parent)
        if net == "const:0" and sink_ref.macro_name not in synthesized_cells:
            throat = pin.pos.offset(pin.signal_dir.opposite)
            if parent.get_block(throat).kind is BlockType.AIR:
                keepout.add(throat)
            continue
        sinks_by_net.setdefault(net, []).append(pin)

    _protect_unconnected_inputs(parent, placement.instances, connected_inputs, keepout)

    macro_nets: list[MacroNet] = []
    for net in sorted(sinks_by_net):
        if net not in drivers:
            raise ValueError(f"Logical net {net!r} has sinks but no driver")
        macro_nets.append(MacroNet(net, drivers[net], sinks_by_net[net]))

    flow_res = run_macro_flow(
        parent,
        macro_nets,
        config=replace(flow_cfg, placer="manual"),
        keepout=keepout,
    )
    if not flow_res.success:
        raise RuntimeError(
            f"Design {design.name!r} 3D macro routing failed: {flow_res.failed_nets} "
            f"(xtalk={flow_res.crosstalk_issues})"
        )

    final_mod = flow_res.module
    for pname, (width, _) in design._inputs.items():
        positions = input_pin_positions[pname]
        if width == 1:
            final_mod.add_port(pname, positions[0], PortDirection.INPUT, signal_dir=Direction.EAST)
        else:
            final_mod.add_bus(pname, positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    for pname, (width, _) in design._outputs.items():
        positions = output_pin_positions[pname]
        if width == 1:
            final_mod.add_port(pname, positions[0], PortDirection.OUTPUT, signal_dir=Direction.EAST)
        else:
            final_mod.add_bus(pname, positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)

    return DesignCompileResult(
        module=final_mod,
        flow=flow_res,
        placement=placement,
        synthesized_cells=synthesized_cells,
        density=flow_res.density,
    )


__all__ = ["compile_design"]
