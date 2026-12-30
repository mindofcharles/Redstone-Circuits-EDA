"""Generic 3D module abutment, density profiling, and pitch-adapting seam bus connectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from rsceda.hdl.blade_tiler import (
    place_z_glitchfree_1wide_lane,
    place_z_torch_lane,
    tile_blades_z,
)
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.sim.types import Block, BlockType, Direction, Vec3


@dataclass(frozen=True)
class DensityReport:
    """Bounding-box geometry and voxel occupancy metrics for a 3D ``Module``."""

    lo: Vec3
    hi: Vec3
    size: Vec3
    volume: int
    block_count: int
    glass_blocks: int
    occupancy: float


def measure_occupancy(mod: Module) -> DensityReport:
    """Compute exact bounding volume, non-air block count, and occupancy ratio for ``mod``."""
    bounds = mod.bounds()
    if bounds is None:
        z = Vec3(0, 0, 0)
        return DensityReport(lo=z, hi=z, size=z, volume=0, block_count=0, glass_blocks=0, occupancy=0.0)
    lo, hi = bounds
    size = Vec3(hi.x - lo.x + 1, hi.y - lo.y + 1, hi.z - lo.z + 1)
    volume = size.x * size.y * size.z
    block_count = len(mod._blocks)
    glass_blocks = sum(1 for b in mod._blocks.values() if b.kind is BlockType.GLASS)
    occ = block_count / volume if volume > 0 else 0.0
    return DensityReport(
        lo=lo,
        hi=hi,
        size=size,
        volume=volume,
        block_count=block_count,
        glass_blocks=glass_blocks,
        occupancy=occ,
    )


def place_face_abutted(
    parent: Module,
    child: Module,
    *,
    anchor_lo: Vec3,
    anchor_hi: Vec3,
    face: Direction,
    gap: int = 1,
    align_x: int | None = None,
    align_y: int | None = None,
    align_z: int | None = None,
    rot_cw: int = 0,
    mirror_x: bool = False,
    mirror_z: bool = False,
    name: str,
) -> PlacedInstance:
    """Place ``child`` flush against one face of an anchor bounding box with exact ``gap``."""
    probe = Module("_abut_probe")
    probe.place(child, at=(0, 0, 0), rot_cw=rot_cw, mirror_x=mirror_x, mirror_z=mirror_z, name="p")
    bounds = probe.bounds()
    if bounds is None:
        raise ValueError(f"Cannot abut empty module {child.name!r}")
    c_lo, c_hi = bounds

    tx = (anchor_lo.x if align_x is None else align_x) - c_lo.x
    ty = (anchor_lo.y if align_y is None else align_y) - c_lo.y
    tz = (anchor_lo.z if align_z is None else align_z) - c_lo.z

    if face is Direction.EAST:
        tx = (anchor_hi.x + 1 + gap) - c_lo.x
    elif face is Direction.WEST:
        tx = (anchor_lo.x - 1 - gap) - c_hi.x
    elif face is Direction.SOUTH:
        tz = (anchor_hi.z + 1 + gap) - c_lo.z
    elif face is Direction.NORTH:
        tz = (anchor_lo.z - 1 - gap) - c_hi.z
    elif face is Direction.UP:
        ty = (anchor_hi.y + 1 + gap) - c_lo.y
    elif face is Direction.DOWN:
        ty = (anchor_lo.y - 1 - gap) - c_hi.y

    return parent.place(
        child,
        at=(tx, ty, tz),
        rot_cw=rot_cw,
        mirror_x=mirror_x,
        mirror_z=mirror_z,
        name=name,
    )


def _floor_for(y: int) -> Block:
    return Block.solid() if y <= 0 else Block.glass()


def _route_z_and_y(
    m: Module,
    *,
    x: int,
    y0: int,
    z0: int,
    y1: int,
    z1: int,
    net: str,
    start_dist: int = 0,
    flat_first: bool = False,
) -> int:
    """Route South from ``(x, y0, z0)`` to ``(x, y1, z1)`` using 1-wide stairs + refresh."""
    if z0 > z1:
        return start_dist
    cy = y0
    dist = start_dist
    for zz in range(z0, z1 + 1):
        if flat_first and zz == z0:
            m.set_block((x, cy - 1, zz), _floor_for(cy), allow_shared_solid=True)
            m.set_block((x, cy, zz), Block.dust(), net=net)
            dist += 1
        elif cy < y1:
            cy += 1
            m.set_block((x, cy - 1, zz), Block.glass())
            m.set_block((x, cy, zz), Block.dust(), net=net)
            dist += 1
        elif cy > y1:
            prev_floor = Vec3(x, cy - 1, zz - 1)
            if m.get_block(prev_floor).kind is BlockType.GLASS:
                m.set_block(prev_floor, Block.solid(), net=net, allow_overwrite=True)
            cy -= 1
            m.set_block(
                (x, cy - 1, zz),
                Block.solid() if cy > y1 else _floor_for(cy),
                net=net if cy > y1 else None,
                allow_shared_solid=True,
            )
            m.set_block((x, cy, zz), Block.dust(), net=net)
            dist += 1
        else:
            m.set_block((x, cy - 1, zz), _floor_for(cy), allow_shared_solid=True)
            if dist >= 6 and zz < z1:
                m.set_block((x, cy, zz), Block.repeater(Direction.SOUTH, delay=1), net=net)
                dist = 0
            else:
                m.set_block((x, cy, zz), Block.dust(), net=net)
                dist += 1
    if cy != y1:
        raise ValueError(
            f"Not enough Z span ({z1 - z0 + 1} blocks) to change Y from {y0} to {y1} at x={x}"
        )
    return dist


def connect_abutted_bus_z(
    m: Module,
    src_positions: Sequence[Vec3],
    dst_positions: Sequence[Vec3],
    *,
    y_base: int | None = None,
    net_prefix: str = "seam",
    src_nets: Sequence[str | None] | None = None,
    dst_nets: Sequence[str | None] | None = None,
) -> None:
    """Connect two South-facing parallel buses across a compact 3D seam with X/Y pitch adaptation.

    Assigns non-overlapping horizontal X-jog planes ``y_lane = y0 + 2 * lane`` at the seam
    midpoint ``z_jog`` so arbitrary bit-pitch mismatches (e.g., dense blade ``6p+0, 6p+4`` <->
    bit-sliced ``col_pitch = 2``) adapt cleanly with zero crosstalk.
    """
    if len(src_positions) != len(dst_positions):
        raise ValueError("src_positions and dst_positions must have the same length")
    if not src_positions:
        return

    z_src = src_positions[0].z
    z_dst = dst_positions[0].z
    if z_dst <= z_src + 1:
        raise ValueError(f"Need at least 1 seam block between z_src={z_src} and z_dst={z_dst}")

    lanes: list[list[tuple[int, int]]] = []
    bit_lane: dict[int, int] = {}
    for idx, (sp, dp) in enumerate(zip(src_positions, dst_positions)):
        if sp.x == dp.x:
            continue
        iv = (min(sp.x, dp.x) - 1, max(sp.x, dp.x) + 1)
        placed = False
        for li, segs in enumerate(lanes):
            if all(iv[1] < s[0] or iv[0] > s[1] for s in segs):
                segs.append(iv)
                bit_lane[idx] = li
                placed = True
                break
        if not placed:
            bit_lane[idx] = len(lanes)
            lanes.append([iv])

    z_jog = (z_src + z_dst) // 2
    y_lane0 = (max(p.y for p in (*src_positions, *dst_positions)) + 2) if y_base is None else y_base

    for idx, (sp, dp) in enumerate(zip(src_positions, dst_positions)):
        net = f"{net_prefix}_{idx}"
        if src_nets is not None and src_nets[idx] is not None:
            m.allow_net_coupling(src_nets[idx], net)  # type: ignore[arg-type]
        if dst_nets is not None and dst_nets[idx] is not None:
            m.allow_net_coupling(net, dst_nets[idx])  # type: ignore[arg-type]

        if sp.x == dp.x and sp.y == dp.y:
            dist = 0
            for zz in range(z_src + 1, z_dst):
                m.set_block((sp.x, sp.y - 1, zz), _floor_for(sp.y), allow_shared_solid=True)
                if dist >= 10 and zz < z_dst - 1:
                    m.set_block((sp.x, sp.y, zz), Block.repeater(Direction.SOUTH, delay=1), net=net)
                    dist = 0
                else:
                    m.set_block((sp.x, sp.y, zz), Block.dust(), net=net)
                    dist += 1
            continue

        y_run = (y_lane0 + 3 * bit_lane[idx]) if idx in bit_lane else max(sp.y, dp.y)
        dist = _route_z_and_y(
            m, x=sp.x, y0=sp.y, z0=z_src + 1, y1=y_run, z1=z_jog, net=net, flat_first=True
        )
        if sp.x != dp.x:
            step = 1 if dp.x > sp.x else -1
            hdir = Direction.EAST if step > 0 else Direction.WEST
            for xx in range(sp.x + step, dp.x + step, step):
                m.set_block((xx, y_run - 1, z_jog), _floor_for(y_run), allow_shared_solid=True)
                if dist >= 5 and xx != dp.x:
                    m.set_block((xx, y_run, z_jog), Block.repeater(hdir, delay=1), net=net)
                    dist = 0
                else:
                    m.set_block((xx, y_run, z_jog), Block.dust(), net=net)
                    dist += 1
        _route_z_and_y(
            m, x=dp.x, y0=y_run, z0=z_jog + 1, y1=dp.y, z1=z_dst - 1, net=net, start_dist=dist
        )


__all__ = [
    "DensityReport",
    "connect_abutted_bus_z",
    "measure_occupancy",
    "place_face_abutted",
    "place_z_glitchfree_1wide_lane",
    "place_z_torch_lane",
    "tile_blades_z",
]
