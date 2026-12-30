"""Generic hierarchical 3D macro-to-macro PathFinder router for assembled Modules."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from rsceda.eda.glass_opt import optimize_glass_supports
from rsceda.eda.passes import PostOptContext
from rsceda.eda.router import (
    RouteNetSpec,
    TerminalPin,
    route_3d_pathfinder,
)
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.sim.types import Block, BlockType, Direction, HORIZONTAL_DIRECTIONS, Vec3


@dataclass(frozen=True)
class MacroPin:
    """Physical terminal on a placed macro instance or external boundary."""

    pos: Vec3
    signal_dir: Direction
    cell_net: str | None = None
    is_primary_io: bool = False
    min_power: int = 1
    force_repeater: bool = False

    @classmethod
    def from_port(
        cls,
        inst: PlacedInstance,
        port_name: str,
        parent: Module,
        *,
        force_repeater: bool = False,
    ) -> MacroPin:
        """Build a ``MacroPin`` from a named scalar port on ``inst``."""
        port = inst.port(port_name)
        if port.signal_dir is None:
            raise ValueError(f"Port {port_name!r} on {inst.name!r} has no signal_dir")
        return cls(
            pos=port.pos,
            signal_dir=port.signal_dir,
            cell_net=parent._nets.get(port.pos),
            is_primary_io=False,
            force_repeater=force_repeater,
        )

    @classmethod
    def from_bus(
        cls,
        inst: PlacedInstance,
        bus_name: str,
        parent: Module,
        *,
        force_repeater: bool = False,
    ) -> list[MacroPin]:
        """Build a list of ``MacroPin``s (LSB..MSB) from a named bus on ``inst``."""
        bus = inst.bus(bus_name)
        dirs = bus.signal_dirs
        if dirs is None:
            if bus.signal_dir is None:
                raise ValueError(f"Bus {bus_name!r} on {inst.name!r} has no signal_dir")
            dirs = (bus.signal_dir,) * len(bus.positions)
        return [
            cls(
                pos=p,
                signal_dir=d,
                cell_net=parent._nets.get(p),
                is_primary_io=False,
                force_repeater=force_repeater,
            )
            for p, d in zip(bus.positions, dirs)
        ]

    @classmethod
    def primary_io(
        cls,
        pos: Vec3 | tuple[int, int, int],
        signal_dir: Direction,
    ) -> MacroPin:
        """Build an external primary input or output boundary pin."""
        p = pos if isinstance(pos, Vec3) else Vec3(*pos)
        return cls(pos=p, signal_dir=signal_dir, cell_net=None, is_primary_io=True)


@dataclass(frozen=True)
class MacroNet:
    """Single-driver macro net with optional torch-free routing for clock edges."""

    name: str
    driver: MacroPin
    sinks: tuple[MacroPin, ...]
    allow_torch_vias: bool

    def __init__(
        self,
        name: str,
        driver: MacroPin,
        sinks: Sequence[MacroPin],
        *,
        allow_torch_vias: bool = True,
    ) -> None:
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "driver", driver)
        object.__setattr__(self, "sinks", tuple(sinks))
        object.__setattr__(self, "allow_torch_vias", allow_torch_vias)


@dataclass(frozen=True)
class MacroRouteResult:
    """Outcome summary of a ``route_macros_3d`` invocation."""

    success: bool
    iterations: int
    total_wire_blocks: int
    failed_nets: list[str]
    crosstalk_issues: int
    box_size: Vec3


def _build_driver_terminal(
    pin: MacroPin,
    shift: Vec3,
    fixed_blocks: dict[Vec3, Block],
    fixed_nets: dict[Vec3, str],
) -> TerminalPin:
    sp = pin.pos.add(shift)
    sdir = pin.signal_dir
    if pin.is_primary_io:
        acc = sp.up() if sdir is Direction.UP else sp
        return TerminalPin(
            pin_pos=sp,
            access_pos=acc,
            signal_dir=sdir,
            cell_net=None,
            is_driver=True,
            start_power=1 if sdir is Direction.DOWN else 15,
            is_primary_io=True,
            start_weak_solid=(sdir is Direction.DOWN),
            force_repeater_root=pin.force_repeater,
        )

    acc = sp.offset(sdir)
    blk = fixed_blocks.get(sp)
    cnet = pin.cell_net if pin.cell_net is not None else fixed_nets.get(sp)
    is_strong_driver = blk is not None and blk.kind in (
        BlockType.REPEATER,
        BlockType.COMPARATOR,
        BlockType.TORCH,
    )
    force_rep = pin.force_repeater or (not is_strong_driver and sdir.is_horizontal)
    return TerminalPin(
        pin_pos=sp,
        access_pos=acc,
        signal_dir=sdir,
        cell_net=cnet,
        is_driver=True,
        start_power=15 if is_strong_driver else 12,
        is_primary_io=False,
        force_repeater_root=force_rep,
    )


def _build_sink_terminal(
    pin: MacroPin,
    shift: Vec3,
    fixed_blocks: dict[Vec3, Block],
    fixed_nets: dict[Vec3, str],
) -> TerminalPin:
    sp = pin.pos.add(shift)
    sdir = pin.signal_dir
    if pin.is_primary_io:
        return TerminalPin(
            pin_pos=sp,
            access_pos=sp,
            signal_dir=sdir,
            cell_net=None,
            is_driver=False,
            min_power=pin.min_power,
            is_primary_io=True,
            require_strong_solid=not sdir.is_horizontal,
        )

    acc = sp.offset(sdir.opposite)
    blk = fixed_blocks.get(sp)
    cnet = pin.cell_net if pin.cell_net is not None else fixed_nets.get(sp)
    needs_full_drive = blk is not None and blk.kind in (BlockType.DUST, BlockType.SOLID)
    return TerminalPin(
        pin_pos=sp,
        access_pos=acc,
        signal_dir=sdir,
        cell_net=cnet,
        is_driver=False,
        min_power=15 if needs_full_drive else pin.min_power,
        is_primary_io=needs_full_drive,
        require_strong_solid=not sdir.is_horizontal,
    )


def route_macros_3d(
    parent: Module,
    nets: Sequence[MacroNet],
    *,
    margin_x: int = 3,
    margin_y: int = 3,
    margin_z: int = 3,
    margin_y_bottom: int = 2,
    max_iters: int = 45,
    max_expansions: int = 80_000,
    optimize_glass: bool = True,
    extra_reserved_air: set[Vec3] | None = None,
    driver_pin_only: bool = True,
    repair_congestion: bool = True,
    post_context: PostOptContext | None = None,
) -> MacroRouteResult:
    """Route inter-macro 3D Redstone wires directly inside ``parent`` using PathFinder A*.

    All existing blocks in ``parent`` are treated as fixed macro obstacles. Routed wires
    are added directly to ``parent`` with net couplings and optional glass optimization
    (preserving every fixed macro block untouched).
    """
    if not nets:
        b = parent.bounds()
        sz = Vec3(0, 0, 0) if b is None else Vec3(b[1].x - b[0].x + 1, b[1].y - b[0].y + 1, b[1].z - b[0].z + 1)
        return MacroRouteResult(True, 0, 0, [], 0, sz)

    # Pre-isolate any horizontal DUST macro sink pin with a directional REPEATER(signal_dir)
    # at pin_pos.offset(signal_dir.opposite) so routed wires cannot side-couple into the
    # omnidirectional sink DUST (preventing self-feedback loops and guaranteeing strength 15).
    iso_sinks: dict[tuple[Vec3, Direction], MacroPin] = {}
    for net in nets:
        for sk in net.sinks:
            if sk.is_primary_io or not sk.signal_dir.is_horizontal:
                continue
            blk = parent.get_block(sk.pos)
            if blk.kind is not BlockType.DUST:
                continue
            key = (sk.pos, sk.signal_dir)
            if key in iso_sinks:
                continue
            p_iso = sk.pos.offset(sk.signal_dir.opposite)
            if (
                parent.get_block(p_iso).kind is BlockType.AIR
                and parent.get_block(p_iso.down()).kind is BlockType.AIR
            ):
                iso_net = f"__iso_{net.name}_{p_iso.x}_{p_iso.y}_{p_iso.z}"
                parent.set_block(p_iso.down(), Block.glass())
                parent.set_block(p_iso, Block.repeater(sk.signal_dir, delay=1), net=iso_net)
                orig_net = sk.cell_net if sk.cell_net is not None else parent._nets.get(sk.pos)
                if orig_net is not None:
                    parent.allow_net_coupling(iso_net, orig_net)
                iso_sinks[key] = MacroPin(
                    pos=p_iso,
                    signal_dir=sk.signal_dir,
                    cell_net=iso_net,
                    is_primary_io=False,
                    min_power=1,
                )

    eff_nets: list[MacroNet] = []
    for net in nets:
        new_sinks = [
            iso_sinks.get((sk.pos, sk.signal_dir), sk)
            for sk in net.sinks
        ]
        eff_nets.append(replace(net, sinks=tuple(new_sinks)))

    # Automatically stagger pitch-1 parallel horizontal sink clusters (e.g., dense_binary_ram /
    # dense_binary_rom / dense_binary_regfile x_pitch=1 address pins) by extending odd-parity
    # pins outward by 1 block with a REPEATER(signal_dir), turning every pitch-1 row into two
    # collision-free pitch-2 rows for the 3D router!
    sink_entries: list[tuple[str, MacroPin]] = []
    seen_sk: set[tuple[Vec3, Direction]] = set()
    for net in eff_nets:
        for sk in net.sinks:
            if sk.is_primary_io or not sk.signal_dir.is_horizontal:
                continue
            key = (sk.pos, sk.signal_dir)
            if key not in seen_sk:
                seen_sk.add(key)
                sink_entries.append((net.name, sk))

    by_row: dict[tuple[Direction, int, int], list[tuple[int, str, MacroPin]]] = {}
    for nname, sk in sink_entries:
        if sk.signal_dir in (Direction.NORTH, Direction.SOUTH):
            row_key = (sk.signal_dir, sk.pos.y, sk.pos.z)
            coord = sk.pos.x
        else:
            row_key = (sk.signal_dir, sk.pos.y, sk.pos.x)
            coord = sk.pos.z
        by_row.setdefault(row_key, []).append((coord, nname, sk))

    stagger_map: dict[tuple[Vec3, Direction], MacroPin] = {}
    for row_items in by_row.values():
        if len(row_items) < 2:
            continue
        row_items.sort(key=lambda t: t[0])
        i = 0
        while i < len(row_items):
            j = i
            while j + 1 < len(row_items) and row_items[j + 1][0] == row_items[j][0] + 1:
                j += 1
            if j > i:
                # Contiguous pitch-1 run row_items[i..j]: extend odd offsets (i+1, i+3, ...) by 1
                for k in range(i + 1, j + 1, 2):
                    _, nname, sk = row_items[k]
                    p_ext = sk.pos.offset(sk.signal_dir.opposite)
                    if (
                        parent.get_block(p_ext).kind is BlockType.AIR
                        and parent.get_block(p_ext.down()).kind is BlockType.AIR
                    ):
                        ext_net = f"__stg_{nname}_{p_ext.x}_{p_ext.y}_{p_ext.z}"
                        parent.set_block(p_ext.down(), Block.glass())
                        parent.set_block(p_ext, Block.repeater(sk.signal_dir, delay=1), net=ext_net)
                        orig_net = sk.cell_net if sk.cell_net is not None else parent._nets.get(sk.pos)
                        if orig_net is not None:
                            parent.allow_net_coupling(ext_net, orig_net)
                        stagger_map[(sk.pos, sk.signal_dir)] = MacroPin(
                            pos=p_ext,
                            signal_dir=sk.signal_dir,
                            cell_net=ext_net,
                            is_primary_io=False,
                            min_power=1,
                        )
            i = j + 1

    if stagger_map:
        eff_nets = [
            replace(net, sinks=tuple(stagger_map.get((sk.pos, sk.signal_dir), sk) for sk in net.sinks))
            for net in eff_nets
        ]

    all_pts: list[Vec3] = list(parent._blocks.keys())
    for net in eff_nets:
        all_pts.append(net.driver.pos)
        if not net.driver.is_primary_io:
            all_pts.append(net.driver.pos.offset(net.driver.signal_dir))
        for sk in net.sinks:
            all_pts.append(sk.pos)
            if not sk.is_primary_io:
                all_pts.append(sk.pos.offset(sk.signal_dir.opposite))

    lo_x = min(p.x for p in all_pts)
    lo_y = min(p.y for p in all_pts)
    lo_z = min(p.z for p in all_pts)
    hi_x = max(p.x for p in all_pts)
    hi_y = max(p.y for p in all_pts)
    hi_z = max(p.z for p in all_pts)

    bot_pad = max(margin_y_bottom, 1)
    shift = Vec3(margin_x - lo_x, bot_pad - lo_y, margin_z - lo_z)
    inv_shift = Vec3(-shift.x, -shift.y, -shift.z)

    width = (hi_x - lo_x + 1) + 2 * margin_x
    height = (hi_y - lo_y + 1) + bot_pad + margin_y
    depth = (hi_z - lo_z + 1) + 2 * margin_z

    fixed_blocks = {p.add(shift): blk for p, blk in parent._blocks.items()}
    fixed_nets = {p.add(shift): lbl for p, lbl in parent._nets.items()}
    fixed_couplings = set(parent._allowed_net_pairs)
    # Tag every untagged conductive/opaque fixed block (e.g., floor SOLIDs or glass-optimized
    # supports inside placed macros) with a sentinel net so VoxelIndex.fixed_coupled_ok
    # never allows routed wires to couple electrically through them, while keeping all
    # pre-existing internal macro adjacencies permitted during PathFinder verification.
    existing_fixed_net_names = set(fixed_nets.values())
    has_opaque = False
    for sp, blk in fixed_blocks.items():
        if blk.kind is not BlockType.GLASS and sp not in fixed_nets:
            fixed_nets[sp] = "__macro_opaque__"
            has_opaque = True
    if has_opaque:
        for fn in existing_fixed_net_names:
            fixed_couplings.add(frozenset(("__macro_opaque__", fn)))

    specs: list[RouteNetSpec] = []
    for net in eff_nets:
        if not net.sinks:
            continue
        drv = _build_driver_terminal(net.driver, shift, fixed_blocks, fixed_nets)
        sinks = [
            _build_sink_terminal(sk, shift, fixed_blocks, fixed_nets)
            for sk in net.sinks
        ]
        specs.append(RouteNetSpec(name=net.name, driver=drv, sinks=sinks, allow_torch_vias=net.allow_torch_vias))

    shifted_reserved = (
        {p.add(shift) for p in extra_reserved_air}
        if extra_reserved_air
        else None
    )

    routing = route_3d_pathfinder(
        width=width,
        height=height,
        depth=depth,
        fixed_blocks=fixed_blocks,
        fixed_nets=fixed_nets,
        fixed_couplings=fixed_couplings,
        net_specs=specs,
        max_iters=max_iters,
        max_expansions=max_expansions,
        extra_reserved_air=shifted_reserved,
        # A macro can label wires on both sides of its output repeater with
        # the same net. Make the pin the only allowed contact with that net.
        driver_pin_only=driver_pin_only,
        repair_congestion=repair_congestion,
    )
    box_size = Vec3(width, height, depth)
    if not routing.success:
        return MacroRouteResult(
            success=False,
            iterations=routing.iterations,
            total_wire_blocks=routing.total_wire_blocks,
            failed_nets=list(routing.failed_nets),
            crosstalk_issues=routing.crosstalk_issues,
            box_size=box_size,
        )

    protected_glass: set[Vec3] = set(parent._blocks.keys())
    seg_map: dict[Vec3, tuple[str, int]] = {}
    spec_by_name = {s.name: s for s in specs}

    for net_name, rn in routing.routed_nets.items():
        rnet = f"mr_{net_name}"
        for spos, blk in rn.blocks.items():
            wpos = spos.add(inv_shift)
            if wpos in parent._blocks:
                continue
            label = rnet if spos in rn.tagged else None
            if spos in rn.inverted:
                label = f"inv:{net_name}"
            parent.set_block(wpos, blk, net=label)
        for spos, seg_id in rn.block_seg.items():
            label = f"inv:{net_name}" if spos in rn.inverted else rnet
            seg_map[spos.add(inv_shift)] = (label, seg_id)

        spec = spec_by_name[net_name]
        if spec.driver.cell_net is not None:
            parent.allow_net_coupling(rnet, spec.driver.cell_net)
        for sk in spec.sinks:
            if sk.cell_net is not None:
                parent.allow_net_coupling(rnet, sk.cell_net)
            if sk.is_primary_io and sk.signal_dir is Direction.DOWN and sk.pin_pos.y == 1:
                pocket = sk.pin_pos.down().add(inv_shift)
                for hd in HORIZONTAL_DIRECTIONS:
                    protected_glass.add(pocket.offset(hd))

    if post_context is not None:
        post_context.protected_glass.update(protected_glass)
        post_context.segment_map.update(seg_map)

    if optimize_glass:
        optimize_glass_supports(parent, protected_glass=protected_glass, segment_map=seg_map)

    return MacroRouteResult(
        success=True,
        iterations=routing.iterations,
        total_wire_blocks=routing.total_wire_blocks,
        failed_nets=[],
        crosstalk_issues=0,
        box_size=box_size,
    )


__all__ = [
    "MacroNet",
    "MacroPin",
    "MacroRouteResult",
    "route_macros_3d",
]
