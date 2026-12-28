"""External single-module demonstration breakout harness for 6-face compact modules.

Keeps the synthesized 3D core module completely untouched in the center while
automatically routing neat external extension wires from its arbitrary 6-face
boundary pins (West, East, North, South, Top, Bottom) out to ordered, human-friendly
West input lever panels and East output lamp panels for Minecraft inspection.
"""

from __future__ import annotations

from dataclasses import dataclass

from rsceda.eda.glass_opt import optimize_glass_supports
from rsceda.eda.router import RouteNetSpec, TerminalPin, route_3d_pathfinder
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, BlockType, Direction, Vec3


@dataclass(frozen=True)
class DemoBreakoutResult:
    """Wrapped demonstration module plus landmark coordinates for Minecraft export."""

    module: Module
    core_lo: Vec3
    core_hi: Vec3
    input_panel_origin: Vec3
    output_panel_origin: Vec3
    routing_iterations: int


def _collect_ordered_io(
    module: Module,
) -> tuple[
    list[tuple[str, str, int, Vec3, Direction]],
    list[tuple[str, str, int, Vec3, Direction]],
]:
    """Return ordered lists of ``(net_key, port_name, bit, pos, signal_dir)`` for inputs and outputs."""
    inputs: list[tuple[str, str, int, Vec3, Direction]] = []
    outputs: list[tuple[str, str, int, Vec3, Direction]] = []

    for pname, port in module.ports.items():
        d = port.signal_dir or Direction.EAST
        if port.direction is PortDirection.INPUT:
            inputs.append((f"in_{pname}", pname, 0, port.pos, d))
        else:
            outputs.append((f"out_{pname}", pname, 0, port.pos, d))

    for bname, bus in module.buses.items():
        for bit, pos in enumerate(bus.positions):
            d = bus.bit_signal_dir(bit) or Direction.EAST
            if bus.direction is PortDirection.INPUT:
                inputs.append((f"in_{bname}_{bit}", bname, bit, pos, d))
            else:
                outputs.append((f"out_{bname}_{bit}", bname, bit, pos, d))

    return inputs, outputs


def _panel_z_coords(
    items: list[tuple[str, str, int, Vec3, Direction]],
    *,
    z_start: int,
) -> list[int]:
    """Assign neat Z coordinates with 2-block bit pitch and 3-block inter-bus spacing."""
    zs: list[int] = []
    z_cur = z_start
    prev_port: str | None = None
    for _, pname, _, _, _ in items:
        if prev_port is not None:
            z_cur += 2 if pname == prev_port else 3
        zs.append(z_cur)
        prev_port = pname
    return zs


def wrap_module_for_demo(
    core_module: Module,
    *,
    attach_input_levers: bool = True,
    attach_output_lamps: bool = True,
    max_attempts: int = 4,
) -> DemoBreakoutResult:
    """Wrap an ultra-compact 6-face core ``Module`` with neat external demo I/O panels.

    The core module is placed completely unmodified at the center of an outer routing
    shell, and all external extension wires remain strictly outside the core's 3D
    bounding box (except for recessed bottom-face output tap pockets).
    """
    bounds = core_module.bounds()
    if bounds is None:
        raise ValueError("Cannot wrap an empty Module for demonstration")
    lo, hi = bounds
    cw = hi.x - lo.x + 1
    ch = hi.y - lo.y + 1
    cd = hi.z - lo.z + 1

    # Normalize core to (0, 0, 0) locally before placing inside the breakout shell
    norm_core = core_module
    if lo != Vec3(0, 0, 0):
        shift = Vec3(-lo.x, -lo.y, -lo.z)
        norm_core = Module(core_module.name)
        for p, b in core_module._blocks.items():
            norm_core.set_block(p.add(shift), b, net=core_module._nets.get(p), owner=core_module._owners.get(p))
        norm_core._allowed_net_pairs = set(core_module._allowed_net_pairs)
        for pn, port in core_module.ports.items():
            norm_core.add_port(pn, port.pos.add(shift), port.direction, signal_dir=port.signal_dir)
        for bn, bus in core_module.buses.items():
            norm_core.add_bus(
                bn,
                [p.add(shift) for p in bus.positions],
                bus.direction,
                signal_dir=bus.signal_dir,
                signal_dirs=bus.signal_dirs,
            )

    in_items, out_items = _collect_ordered_io(norm_core)
    has_bot_in = any(d is Direction.UP for _, _, _, _, d in in_items)
    has_bot_out = any(d is Direction.DOWN for _, _, _, _, d in out_items)
    has_top_io = any(d is Direction.DOWN for _, _, _, _, d in in_items) or any(
        d is Direction.UP for _, _, _, _, d in out_items
    )

    # Panel span along Z
    raw_in_zs = _panel_z_coords(in_items, z_start=0)
    raw_out_zs = _panel_z_coords(out_items, z_start=0)
    max_panel_span = max((raw_in_zs[-1] if raw_in_zs else 0), (raw_out_zs[-1] if raw_out_zs else 0)) + 1

    last_err = ""
    for attempt in range(max_attempts):
        extra = attempt * 2
        pad_w = 6 + extra
        pad_e = 6 + extra
        pad_z = 5 + extra
        pad_bot = (7 if has_bot_in else (4 if has_bot_out else 2)) + extra
        pad_top = (5 if has_top_io else 3) + extra

        outer_w = pad_w + cw + pad_e + 4  # extra x=0..1 west lever plinth, x=W-2..W-1 east lamp
        outer_h = pad_bot + ch + pad_top
        outer_d = max(cd + 2 * pad_z, max_panel_span + 4)

        core_x0 = pad_w + 2
        core_y0 = pad_bot
        core_z0 = (outer_d - cd) // 2

        in_z0 = max(2, (outer_d - (raw_in_zs[-1] + 1 if raw_in_zs else 1)) // 2)
        out_z0 = max(2, (outer_d - (raw_out_zs[-1] + 1 if raw_out_zs else 1)) // 2)
        in_zs = [z + in_z0 for z in raw_in_zs]
        out_zs = [z + out_z0 for z in raw_out_zs]

        # Place panels at comfortable eye level aligned near the core's lower deck
        panel_y = max(2, core_y0 + 1)
        if panel_y >= outer_h - 1:
            panel_y = max(1, outer_h - 2)

        wrapper = Module(f"demo_{norm_core.name}")
        wrapper.place(norm_core, at=(core_x0, core_y0, core_z0), name="core")

        fixed_blocks: dict[Vec3, Block] = dict(wrapper._blocks)
        fixed_nets: dict[Vec3, str] = dict(wrapper._nets)
        fixed_couplings: set[frozenset[str]] = set(wrapper._allowed_net_pairs)

        # Keep ALL external demo routing strictly outside the core bounding box!
        core_reserved: set[Vec3] = set()
        for cx in range(core_x0, core_x0 + cw):
            for cy in range(core_y0, core_y0 + ch):
                for cz in range(core_z0, core_z0 + cd):
                    v = Vec3(cx, cy, cz)
                    if v not in fixed_blocks:
                        core_reserved.add(v)

        specs: list[RouteNetSpec] = []
        ext_couplings: list[tuple[str, str]] = []
        panel_in_pos: dict[tuple[str, int], Vec3] = {}
        panel_out_pos: dict[tuple[str, int], Vec3] = {}
        # Track bottom-input 2-torch columns and bottom-output dust taps placed into wrapper
        extra_fixed_valid = True

        # 1. Build input breakout route specs (West Lever Panel -> Core 6-face input)
        for (net_key, pname, bit, local_pos, sdir), z_p in zip(in_items, in_zs):
            pin_w = local_pos.add(Vec3(core_x0, core_y0, core_z0))
            core_net = fixed_nets.get(pin_w)
            core_blk = fixed_blocks.get(pin_w, Block.air())
            drv_p = Vec3(2, panel_y, z_p)
            panel_in_pos[(pname, bit)] = drv_p
            rnet = f"demo_{net_key}"

            if sdir.is_horizontal:
                sink_p = pin_w.offset(sdir.opposite)
                # Horizontal cell REPEATER allows weak solid; DUST requires DUST/REPEATER/strong SOLID.
                is_rep_pin = core_blk.kind is BlockType.REPEATER
                sink = TerminalPin(
                    pin_pos=pin_w,
                    access_pos=sink_p,
                    signal_dir=sdir,
                    cell_net=core_net,
                    is_driver=False,
                    min_power=1,
                    is_primary_io=not is_rep_pin,
                )
                if core_net is not None:
                    ext_couplings.append((rnet, core_net))
            elif sdir is Direction.DOWN:
                # Top-face input: SOLID(pin_w) <- DUST(pin_w+1Y) <- strongly powered SOLID(pin_w+2Y).
                # Keeps all breakout wiring strictly at y >= core_y0 + CH (zero core intrusion!).
                dust_p = pin_w.up(1)
                sink_p = pin_w.up(2)
                if sink_p.y >= outer_h or dust_p in fixed_blocks or sink_p in fixed_blocks:
                    extra_fixed_valid = False
                    break
                n_ttap = f"demo_ttap_{net_key}"
                wrapper.set_block(dust_p, Block.dust(), net=n_ttap)
                fixed_blocks[dust_p] = Block.dust()
                fixed_nets[dust_p] = n_ttap
                if core_net is not None:
                    wrapper.allow_net_coupling(n_ttap, core_net)
                    fixed_couplings.add(frozenset((n_ttap, core_net)))
                ext_couplings.append((rnet, n_ttap))
                sink = TerminalPin(
                    pin_pos=dust_p,
                    access_pos=sink_p,
                    signal_dir=Direction.DOWN,
                    cell_net=n_ttap,
                    is_driver=False,
                    min_power=1,
                    is_primary_io=True,
                    require_strong_solid=True,
                )
            else:
                # Bottom-face input (sdir == UP): 1x1 non-inverting 2-torch elevator under SOLID(pin_w).
                t1 = pin_w.down(1)
                s2 = pin_w.down(2)
                t3 = pin_w.down(3)
                sink_p = pin_w.down(4)
                if sink_p.y < 1 or any(p in fixed_blocks for p in (t1, s2, t3, sink_p)):
                    extra_fixed_valid = False
                    break
                n_t1 = f"demo_bt1_{net_key}"
                n_s2 = f"demo_bt2_{net_key}"
                n_t3 = f"demo_bt3_{net_key}"
                wrapper.set_block(t1, Block.torch(Direction.DOWN), net=n_t1)
                wrapper.set_block(s2, Block.solid(), net=n_s2)
                wrapper.set_block(t3, Block.torch(Direction.DOWN), net=n_t3)
                fixed_blocks[t1] = Block.torch(Direction.DOWN)
                fixed_blocks[s2] = Block.solid()
                fixed_blocks[t3] = Block.torch(Direction.DOWN)
                fixed_nets[t1] = n_t1
                fixed_nets[s2] = n_s2
                fixed_nets[t3] = n_t3
                if core_net is not None:
                    wrapper.allow_net_coupling(n_t1, core_net)
                    fixed_couplings.add(frozenset((n_t1, core_net)))
                wrapper.allow_net_coupling(n_t1, n_s2)
                wrapper.allow_net_coupling(n_s2, n_t3)
                fixed_couplings.add(frozenset((n_t1, n_s2)))
                fixed_couplings.add(frozenset((n_s2, n_t3)))
                ext_couplings.append((rnet, n_t3))
                sink = TerminalPin(
                    pin_pos=t3,
                    access_pos=sink_p,
                    signal_dir=Direction.UP,
                    cell_net=n_t3,
                    is_driver=False,
                    min_power=1,
                    is_primary_io=True,
                    require_strong_solid=True,
                )

            drv = TerminalPin(
                pin_pos=drv_p,
                access_pos=drv_p,
                signal_dir=Direction.EAST,
                cell_net=None,
                is_driver=True,
                start_power=15,
                is_primary_io=True,
            )
            specs.append(RouteNetSpec(name=net_key, driver=drv, sinks=[sink]))

        if not extra_fixed_valid:
            continue

        # 2. Build output breakout route specs (Core 6-face output -> East Lamp Panel)
        for (net_key, pname, bit, local_pos, sdir), z_p in zip(out_items, out_zs):
            pin_w = local_pos.add(Vec3(core_x0, core_y0, core_z0))
            core_net = fixed_nets.get(pin_w)
            sink_p = Vec3(outer_w - 3, panel_y, z_p)
            panel_out_pos[(pname, bit)] = sink_p
            rnet = f"demo_{net_key}"

            if sdir.is_horizontal:
                drv_p = pin_w.offset(sdir)
                drv = TerminalPin(
                    pin_pos=pin_w,
                    access_pos=drv_p,
                    signal_dir=sdir,
                    cell_net=core_net,
                    is_driver=True,
                    start_power=15,
                    is_primary_io=False,
                    force_repeater_root=True,
                )
                if core_net is not None:
                    ext_couplings.append((rnet, core_net))
            elif sdir is Direction.UP:
                # Top-face output: DUST directly on top of core's strongly powered SOLID(pin_w).
                drv_p = pin_w.up(1)
                drv = TerminalPin(
                    pin_pos=pin_w,
                    access_pos=drv_p,
                    signal_dir=Direction.UP,
                    cell_net=core_net,
                    is_driver=True,
                    start_power=15,
                    is_primary_io=True,
                )
                if core_net is not None:
                    ext_couplings.append((rnet, core_net))
            else:
                # Bottom-face output (sdir == DOWN): DUST in reserved open pocket pin_w.down()
                # weakly powers SOLID at pin_w.down(2), exiting horizontally via REPEATER.
                pocket = pin_w.down(1)
                drv_p = pin_w.down(2)
                if drv_p.y < 1 or pocket in fixed_blocks or drv_p in fixed_blocks:
                    extra_fixed_valid = False
                    break
                core_reserved.discard(pocket)
                n_tap = f"demo_btap_{net_key}"
                wrapper.set_block(pocket, Block.dust(), net=n_tap)
                fixed_blocks[pocket] = Block.dust()
                fixed_nets[pocket] = n_tap
                if core_net is not None:
                    wrapper.allow_net_coupling(n_tap, core_net)
                    fixed_couplings.add(frozenset((n_tap, core_net)))
                ext_couplings.append((rnet, n_tap))
                drv = TerminalPin(
                    pin_pos=pocket,
                    access_pos=drv_p,
                    signal_dir=Direction.DOWN,
                    cell_net=n_tap,
                    is_driver=True,
                    start_power=1,
                    is_primary_io=True,
                    start_weak_solid=True,
                )

            sink = TerminalPin(
                pin_pos=sink_p,
                access_pos=sink_p,
                signal_dir=Direction.EAST,
                cell_net=None,
                is_driver=False,
                min_power=1,
                is_primary_io=True,
            )
            specs.append(RouteNetSpec(name=net_key, driver=drv, sinks=[sink]))

        if not extra_fixed_valid:
            continue

        # Reserve the entire West lever panel zone (x in 0..1) and East lamp panel zone
        # (x in outer_w-2..outer_w-1) so breakout wires never weave between levers or lamps
        # and can never couple back from strongly powered output lamps.
        for x_r in (0, 1, outer_w - 2, outer_w - 1):
            for y_r in range(outer_h):
                for z_r in range(outer_d):
                    core_reserved.add(Vec3(x_r, y_r, z_r))

        # Route all external extension wires strictly outside the core bounding box
        routing = route_3d_pathfinder(
            width=outer_w,
            height=outer_h,
            depth=outer_d,
            fixed_blocks=fixed_blocks,
            fixed_nets=fixed_nets,
            fixed_couplings=fixed_couplings,
            net_specs=specs,
            max_iters=45,
            max_expansions=65_000,
            extra_reserved_air=core_reserved,
        )
        if not routing.success:
            last_err = f"Breakout routing failed (failed={routing.failed_nets}, xtalk={routing.crosstalk_issues})"
            continue

        # Materialize routed breakout wires with distinct "demo_" net prefix (for gray concrete!)
        core_block_coords = set(fixed_blocks.keys())
        demo_seg_map: dict[Vec3, tuple[str, int]] = {}
        for net_key, rn in routing.routed_nets.items():
            rnet = f"demo_{net_key}"
            for pos, blk in rn.blocks.items():
                if pos in wrapper._blocks:
                    continue
                wrapper.set_block(pos, blk, net=rnet if pos in rn.tagged else None, owner="demo_wire")
            for pos, seg_id in rn.block_seg.items():
                demo_seg_map[pos] = (rnet, seg_id)
        for na, nb in ext_couplings:
            wrapper.allow_net_coupling(na, nb)

        # Optimize unnecessary GLASS on the external breakout wires ONLY (keep core 100% untouched!)
        optimize_glass_supports(wrapper, protected_glass=core_block_coords, segment_map=demo_seg_map)

        # Attach neat West input levers and East output lamps & register clean external ports/buses
        lever_pos_map: dict[tuple[str, int], Vec3] = {}
        for _, pname, bit, _, _ in in_items:
            p_in = panel_in_pos[(pname, bit)]
            if attach_input_levers:
                lv_p = p_in.offset(Direction.WEST)
                wrapper.set_block(lv_p.down(), Block.solid(), owner="demo_panel", allow_shared_solid=True)
                wrapper.set_block(lv_p, Block.lever(Direction.DOWN, powered=False), owner="demo_panel")
                lever_pos_map[(pname, bit)] = lv_p
            else:
                lever_pos_map[(pname, bit)] = p_in

        for _, pname, bit, _, _ in out_items:
            p_out = panel_out_pos[(pname, bit)]
            if attach_output_lamps:
                rep_p = p_out.offset(Direction.EAST, 1)
                lamp_p = p_out.offset(Direction.EAST, 2)
                wrapper.set_block(rep_p.down(), Block.solid(), owner="demo_panel", allow_shared_solid=True)
                wrapper.set_block(rep_p, Block.repeater(Direction.EAST, delay=1), owner="demo_panel")
                wrapper.set_block(lamp_p.down(), Block.solid(), owner="demo_panel", allow_shared_solid=True)
                wrapper.set_block(lamp_p, Block.lamp(), owner="demo_panel")

        for pname, port in norm_core.ports.items():
            if port.direction is PortDirection.INPUT:
                wrapper.add_port(pname, lever_pos_map[(pname, 0)], PortDirection.INPUT, signal_dir=Direction.EAST)
            else:
                wrapper.add_port(pname, panel_out_pos[(pname, 0)], PortDirection.OUTPUT, signal_dir=Direction.EAST)

        for bname, bus in norm_core.buses.items():
            if bus.direction is PortDirection.INPUT:
                wrapper.add_bus(
                    bname,
                    [lever_pos_map[(bname, b)] for b in range(bus.width)],
                    PortDirection.INPUT,
                    signal_dir=Direction.EAST,
                )
            else:
                wrapper.add_bus(
                    bname,
                    [panel_out_pos[(bname, b)] for b in range(bus.width)],
                    PortDirection.OUTPUT,
                    signal_dir=Direction.EAST,
                )

        wrapper.to_world(validate=True, verify_crosstalk=True)
        in_orig = Vec3(1, panel_y, in_zs[0] if in_zs else core_z0)
        out_orig = Vec3(outer_w - 1, panel_y, out_zs[0] if out_zs else core_z0)
        return DemoBreakoutResult(
            module=wrapper,
            core_lo=Vec3(core_x0, core_y0, core_z0),
            core_hi=Vec3(core_x0 + cw - 1, core_y0 + ch - 1, core_z0 + cd - 1),
            input_panel_origin=in_orig,
            output_panel_origin=out_orig,
            routing_iterations=routing.iterations,
        )

    raise RuntimeError(f"wrap_module_for_demo failed after {max_attempts} attempts: {last_err}")
