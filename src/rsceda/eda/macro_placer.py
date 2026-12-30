"""Deterministic 3D macro floorplanner supporting manual, abutted, and auto-packed layouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from rsceda.hdl.module import Module, PlacedInstance
from rsceda.sim.types import Direction, Vec3


@dataclass(frozen=True)
class MacroPlacementConstraint:
    """Optional physical placement, orientation, or face-abutment constraint for a macro."""

    at: tuple[int, int, int] | None = None
    rot_cw: int = 0
    mirror_x: bool = False
    mirror_z: bool = False
    abut_to: str | None = None
    abut_face: Direction | None = None
    abut_gap: int = 4

    def __post_init__(self) -> None:
        if self.at is not None and self.abut_to is not None:
            raise ValueError("Cannot set both 'at' and 'abut_to' on MacroPlacementConstraint")
        if (self.abut_to is None) != (self.abut_face is None):
            raise ValueError("'abut_to' and 'abut_face' must be specified together")
        if self.abut_gap < 0:
            raise ValueError("abut_gap must be >= 0")


@dataclass(frozen=True)
class MacroSpec:
    """Macro module instance together with its optional placement constraint."""

    name: str
    module: Module
    constraint: MacroPlacementConstraint = MacroPlacementConstraint()


@dataclass(frozen=True)
class MacroConnection:
    """Weighted logical affinity between two macros (with optional local pin positions)."""

    src_macro: str
    dst_macro: str
    weight: float = 1.0
    src_pin_local: Vec3 | None = None
    dst_pin_local: Vec3 | None = None


@dataclass(frozen=True)
class MacroPlacementResult:
    """Materialized parent ``Module`` with all macros placed and their handles indexed."""

    module: Module
    instances: dict[str, PlacedInstance]
    origins: dict[str, Vec3]
    bounds: tuple[Vec3, Vec3] | None


def _oriented_bounds(
    sub: Module,
    *,
    rot_cw: int = 0,
    mirror_x: bool = False,
    mirror_z: bool = False,
) -> tuple[Vec3, Vec3, Vec3]:
    probe = Module("_macro_probe")
    probe.place(sub, at=(0, 0, 0), rot_cw=rot_cw, mirror_x=mirror_x, mirror_z=mirror_z, name="p")
    b = probe.bounds()
    if b is None:
        z = Vec3(0, 0, 0)
        return z, z, z
    lo, hi = b
    size = Vec3(hi.x - lo.x + 1, hi.y - lo.y + 1, hi.z - lo.z + 1)
    return lo, hi, size


def _transform_pin_offset(
    pin: Vec3,
    lo_local: Vec3,
    *,
    rot_cw: int = 0,
    mirror_x: bool = False,
    mirror_z: bool = False,
) -> Vec3:
    t = pin.transform(rot_cw=rot_cw, mirror_x=mirror_x, mirror_z=mirror_z)
    return Vec3(t.x - lo_local.x, t.y - lo_local.y, t.z - lo_local.z)


def _aabb_conflicts(
    lo_a: Vec3,
    hi_a: Vec3,
    lo_b: Vec3,
    hi_b: Vec3,
    gap: tuple[int, int, int],
) -> bool:
    gx, gy, gz = gap
    return not (
        hi_a.x + gx < lo_b.x
        or hi_b.x + gx < lo_a.x
        or hi_a.y + gy < lo_b.y
        or hi_b.y + gy < lo_a.y
        or hi_a.z + gz < lo_b.z
        or hi_b.z + gz < lo_a.z
    )


def _global_bbox(boxes: Mapping[str, tuple[Vec3, Vec3]]) -> tuple[Vec3, Vec3]:
    lo_x = min(b[0].x for b in boxes.values())
    lo_y = min(b[0].y for b in boxes.values())
    lo_z = min(b[0].z for b in boxes.values())
    hi_x = max(b[1].x for b in boxes.values())
    hi_y = max(b[1].y for b in boxes.values())
    hi_z = max(b[1].z for b in boxes.values())
    return Vec3(lo_x, lo_y, lo_z), Vec3(hi_x, hi_y, hi_z)


def _candidate_origins_for_box(
    anchor_lo: Vec3,
    anchor_hi: Vec3,
    size: Vec3,
    gap: tuple[int, int, int],
) -> list[Vec3]:
    gx, gy, gz = gap
    sx, sy, sz = size.x, size.y, size.z
    ax_mid = (anchor_lo.x + anchor_hi.x + 1 - sx) // 2
    az_mid = (anchor_lo.z + anchor_hi.z + 1 - sz) // 2
    xs = (anchor_lo.x, anchor_hi.x - sx + 1, ax_mid)
    ys = (1, max(1, anchor_lo.y), max(1, anchor_hi.y - sy + 1))
    zs = (anchor_lo.z, anchor_hi.z - sz + 1, az_mid)

    cands: list[Vec3] = []
    # East and West faces
    for x in (anchor_hi.x + 1 + gx, anchor_lo.x - gx - sx):
        for y in ys:
            for z in zs:
                cands.append(Vec3(x, y, z))
    # South and North faces
    for z in (anchor_hi.z + 1 + gz, anchor_lo.z - gz - sz):
        for x in xs:
            for y in ys:
                cands.append(Vec3(x, y, z))
    # Top face (vertical 3D stacking)
    y_top = anchor_hi.y + 1 + gy
    for x in xs:
        for z in zs:
            cands.append(Vec3(x, y_top, z))
    # Bottom face if clearance above y=1 allows
    y_bot = anchor_lo.y - gy - sy
    if y_bot >= 1:
        for x in xs:
            for z in zs:
                cands.append(Vec3(x, y_bot, z))
    return cands


def _abut_target(
    anchor_lo: Vec3,
    anchor_hi: Vec3,
    size: Vec3,
    face: Direction,
    gap: int,
) -> Vec3:
    sx, sy, sz = size.x, size.y, size.z
    tx = anchor_lo.x
    ty = max(1, anchor_lo.y)
    tz = anchor_lo.z
    if face is Direction.EAST:
        tx = anchor_hi.x + 1 + gap
    elif face is Direction.WEST:
        tx = anchor_lo.x - gap - sx
    elif face is Direction.SOUTH:
        tz = anchor_hi.z + 1 + gap
    elif face is Direction.NORTH:
        tz = anchor_lo.z - gap - sz
    elif face is Direction.UP:
        ty = anchor_hi.y + 1 + gap
    elif face is Direction.DOWN:
        ty = anchor_lo.y - gap - sy
    return Vec3(tx, ty, tz)


def place_macros_3d(
    name: str,
    macros: Sequence[MacroSpec],
    connections: Sequence[MacroConnection] = (),
    *,
    mode: str = "auto_3d_pack",
    gap: tuple[int, int, int] = (5, 3, 5),
    io_affinity: Mapping[str, tuple[float, float]] | None = None,
) -> MacroPlacementResult:
    """Place a collection of 3D macro ``Module``s into a parent ``Module``.

    Supports:
    - Explicit pinned coordinates (``MacroPlacementConstraint(at=...)``)
    - Relative face-abutment constraints (``abut_to`` + ``abut_face`` + ``abut_gap``)
    - Automatic deterministic 3D bin-packing + wirelength-guided placement (``mode="auto_3d_pack"``)
    """
    if mode not in ("manual", "auto_3d_pack"):
        raise ValueError(f"Unsupported macro placer mode {mode!r} (expected 'manual' or 'auto_3d_pack')")

    if not macros:
        return MacroPlacementResult(Module(name), {}, {}, None)

    by_name: dict[str, MacroSpec] = {}
    local_lo: dict[str, Vec3] = {}
    sizes: dict[str, Vec3] = {}
    for spec in macros:
        if spec.name in by_name:
            raise ValueError(f"Duplicate macro name {spec.name!r}")
        by_name[spec.name] = spec
        c = spec.constraint
        lo_l, _, sz = _oriented_bounds(
            spec.module,
            rot_cw=c.rot_cw,
            mirror_x=c.mirror_x,
            mirror_z=c.mirror_z,
        )
        local_lo[spec.name] = lo_l
        sizes[spec.name] = sz

    # Build symmetric per-macro connection lists with normalized pin offsets.
    adj: dict[str, list[tuple[str, float, Vec3, Vec3]]] = {m.name: [] for m in macros}
    conn_weight: dict[str, float] = {m.name: 0.0 for m in macros}
    for conn in connections:
        if conn.src_macro not in by_name or conn.dst_macro not in by_name:
            continue
        if conn.src_macro == conn.dst_macro:
            continue
        cs = by_name[conn.src_macro].constraint
        cd = by_name[conn.dst_macro].constraint
        ssz = sizes[conn.src_macro]
        dsz = sizes[conn.dst_macro]
        sp_off = (
            _transform_pin_offset(
                conn.src_pin_local,
                local_lo[conn.src_macro],
                rot_cw=cs.rot_cw,
                mirror_x=cs.mirror_x,
                mirror_z=cs.mirror_z,
            )
            if conn.src_pin_local is not None
            else Vec3(ssz.x // 2, ssz.y // 2, ssz.z // 2)
        )
        dp_off = (
            _transform_pin_offset(
                conn.dst_pin_local,
                local_lo[conn.dst_macro],
                rot_cw=cd.rot_cw,
                mirror_x=cd.mirror_x,
                mirror_z=cd.mirror_z,
            )
            if conn.dst_pin_local is not None
            else Vec3(dsz.x // 2, dsz.y // 2, dsz.z // 2)
        )
        adj[conn.src_macro].append((conn.dst_macro, conn.weight, sp_off, dp_off))
        adj[conn.dst_macro].append((conn.src_macro, conn.weight, dp_off, sp_off))
        conn_weight[conn.src_macro] += conn.weight
        conn_weight[conn.dst_macro] += conn.weight

    placed_lo: dict[str, Vec3] = {}
    placed_boxes: dict[str, tuple[Vec3, Vec3]] = {}
    has_pinned = False

    def _record(mname: str, lo_target: Vec3) -> None:
        sz = sizes[mname]
        hi_target = Vec3(
            lo_target.x + max(0, sz.x - 1),
            lo_target.y + max(0, sz.y - 1),
            lo_target.z + max(0, sz.z - 1),
        )
        placed_lo[mname] = lo_target
        placed_boxes[mname] = (lo_target, hi_target)

    # 1. Explicitly pinned macros
    for spec in macros:
        if spec.constraint.at is not None:
            has_pinned = True
            _record(spec.name, Vec3(*spec.constraint.at))

    # 2. Abutted macros (resolved once their anchors are placed)
    pending_abut = [spec for spec in macros if spec.constraint.abut_to is not None]
    for spec in pending_abut:
        assert spec.constraint.abut_to is not None
        if spec.constraint.abut_to not in by_name:
            raise ValueError(
                f"Macro {spec.name!r} abuts unknown anchor {spec.constraint.abut_to!r}"
            )

    def _place_ready_abuts() -> None:
        progressed = True
        while progressed:
            progressed = False
            still_waiting: list[MacroSpec] = []
            for spec in pending_abut:
                anchor_name = spec.constraint.abut_to
                face = spec.constraint.abut_face
                assert anchor_name is not None and face is not None
                if anchor_name not in placed_boxes:
                    still_waiting.append(spec)
                    continue
                a_lo, a_hi = placed_boxes[anchor_name]
                sz = sizes[spec.name]
                lo_t = _abut_target(a_lo, a_hi, sz, face, spec.constraint.abut_gap)
                # Step outward along face if another placed macro occupies the target.
                while any(
                    _aabb_conflicts(
                        lo_t,
                        Vec3(lo_t.x + sz.x - 1, lo_t.y + sz.y - 1, lo_t.z + sz.z - 1),
                        ob[0],
                        ob[1],
                        (1, 1, 1),
                    )
                    for oname, ob in placed_boxes.items()
                    if oname != anchor_name
                ):
                    lo_t = lo_t.offset(face, 2)
                _record(spec.name, lo_t)
                progressed = True
            pending_abut[:] = still_waiting

    _place_ready_abuts()

    # 3. Unconstrained macros
    unconstrained = [
        spec
        for spec in macros
        if spec.constraint.at is None and spec.constraint.abut_to is None
    ]
    if unconstrained and mode == "manual":
        names = [s.name for s in unconstrained]
        raise ValueError(
            f"Unconstrained macro(s) {names} require MacroFlowConfig(placer='auto_3d_pack') "
            "or explicit at=/abut_to= placement constraints"
        )

    aff = io_affinity or {}
    unconstrained.sort(
        key=lambda s: (
            -(sizes[s.name].x * sizes[s.name].y * sizes[s.name].z),
            -conn_weight[s.name],
            s.name,
        )
    )

    for spec in unconstrained:
        sz = sizes[spec.name]
        if not placed_boxes:
            _record(spec.name, Vec3(0, 1, 0))
            _place_ready_abuts()
            continue

        cur_lo, cur_hi = _global_bbox(placed_boxes)
        cur_vol = (
            (cur_hi.x - cur_lo.x + 1)
            * (cur_hi.y - cur_lo.y + 1)
            * (cur_hi.z - cur_lo.z + 1)
        )

        cand_set: set[Vec3] = set()
        for a_lo, a_hi in placed_boxes.values():
            cand_set.update(_candidate_origins_for_box(a_lo, a_hi, sz, gap))
        # Always include outer global envelope candidates so a legal spot always exists.
        cand_set.update(_candidate_origins_for_box(cur_lo, cur_hi, sz, gap))

        in_w, out_w = aff.get(spec.name, (0.0, 0.0))
        best_key: tuple[float, int, int, int] | None = None
        best_lo: Vec3 | None = None

        for cand in sorted(cand_set):
            hi_c = Vec3(cand.x + sz.x - 1, cand.y + sz.y - 1, cand.z + sz.z - 1)
            if any(_aabb_conflicts(cand, hi_c, ob[0], ob[1], gap) for ob in placed_boxes.values()):
                continue

            wl = 0.0
            for nbr, weight, my_off, nbr_off in adj[spec.name]:
                nbr_lo = placed_lo.get(nbr)
                if nbr_lo is None:
                    continue
                p1 = cand.add(my_off)
                p2 = nbr_lo.add(nbr_off)
                wl += weight * (
                    abs(p1.x - p2.x) + 1.15 * abs(p1.y - p2.y) + abs(p1.z - p2.z)
                )

            n_lo_x = min(cur_lo.x, cand.x)
            n_lo_y = min(cur_lo.y, cand.y)
            n_lo_z = min(cur_lo.z, cand.z)
            n_hi_x = max(cur_hi.x, hi_c.x)
            n_hi_y = max(cur_hi.y, hi_c.y)
            n_hi_z = max(cur_hi.z, hi_c.z)
            new_w = n_hi_x - n_lo_x + 1
            new_h = n_hi_y - n_lo_y + 1
            new_d = n_hi_z - n_lo_z + 1
            delta_vol = (new_w * new_h * new_d) - cur_vol
            io_bias = 0.25 * (in_w * cand.x - out_w * (cand.x + sz.x))
            score = wl + 0.004 * delta_vol + 0.15 * (new_w + new_h + new_d) + io_bias

            key = (score, cand.x, cand.y, cand.z)
            if best_key is None or key < best_key:
                best_key = key
                best_lo = cand

        assert best_lo is not None
        _record(spec.name, best_lo)
        _place_ready_abuts()

    if pending_abut:
        cycle_names = [s.name for s in pending_abut]
        raise ValueError(f"Unresolved cyclic abutment constraints involving: {cycle_names}")

    # Normalize auto-only layouts so coordinates start cleanly at (0, 1, 0).
    shift = Vec3(0, 0, 0)
    if not has_pinned and placed_boxes:
        glo, _ = _global_bbox(placed_boxes)
        shift = Vec3(-glo.x, 1 - glo.y, -glo.z)

    parent = Module(name)
    instances: dict[str, PlacedInstance] = {}
    final_origins: dict[str, Vec3] = {}
    for spec in macros:
        c = spec.constraint
        lo_t = placed_lo[spec.name].add(shift)
        lo_l = local_lo[spec.name]
        at = Vec3(lo_t.x - lo_l.x, lo_t.y - lo_l.y, lo_t.z - lo_l.z)
        inst = parent.place(
            spec.module,
            at=at,
            rot_cw=c.rot_cw,
            mirror_x=c.mirror_x,
            mirror_z=c.mirror_z,
            name=spec.name,
        )
        instances[spec.name] = inst
        final_origins[spec.name] = lo_t

    return MacroPlacementResult(
        module=parent,
        instances=instances,
        origins=final_origins,
        bounds=parent.bounds(),
    )


__all__ = [
    "MacroConnection",
    "MacroPlacementConstraint",
    "MacroPlacementResult",
    "MacroSpec",
    "place_macros_3d",
]
