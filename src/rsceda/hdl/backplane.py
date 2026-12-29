"""Reusable multi-floor torch-via PCB BackplaneRouter for large multi-module 3D CPUs.

Architecture:
- Single-floor mode (``track_floors == 1``, 9 blocks tall, ``z_pitch = 4``):
  - Layer 0 (``y_base``): Source stubs entering from South and/or North.
  - Up-Via 0->1: 1x1 non-inverting (+4) torch tower at ``(x_src, z_track)``.
  - Layer 1 (``y_base + 4``): East-West X-tracks at ``z_track`` with Left-Edge interval packing.
  - Up-Via 1->2: Repeater tap at ``z_track + 1`` into 1x1 torch tower at ``(x_dst, z_track + 2)``.
  - Layer 2 (``y_base + 8``): Destination stubs exiting to South and/or North.

- Multi-floor mode (``track_floors > 1``, ``4 * track_floors + 5`` blocks tall, ``z_pitch = 6``):
  Each 6-block Z group holds ``track_floors`` vertically stacked X-track floors at
  ``y_f = y_base + 4 + 4 * f`` (``f = 0 .. track_floors - 1``), achieving
  ``6 / track_floors`` Z blocks per track while keeping every vertical via isolated
  from every horizontal track by at least 2 blocks:
  - ``z_base + 0``: Source 1x1 non-inverting torch towers (``y_src .. y_f``).
  - ``z_base + 1``: ``REPEATER(SOUTH)`` at ``y_f`` (and ``REPEATER(NORTH)`` at ``y_src``).
  - ``z_base + 2``: Stacked East-West X-tracks on floors ``y_0 .. y_{F-1}``.
  - ``z_base + 3``: ``REPEATER(SOUTH)`` tap at ``y_f`` into destination tower.
  - ``z_base + 4``: Destination 1x1 non-inverting torch towers (``y_f .. y_dst``).
  - ``z_base + 5``: Exit ``REPEATER(SOUTH)`` at ``y_dst`` and full air isolation buffer.

All source and destination X columns share a unified allocator enforcing
``|x_a - x_b| >= col_clearance`` (minimum 2), preventing block collisions and
cross-net dust coupling by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

from rsceda.hdl.module import Module
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


@dataclass(frozen=True)
class BackplaneNet:
    """Geometry summary for a single routed net on a BackplaneRouter."""

    name: str
    net_id: str
    z_track: int
    src_entry: Vec3
    dst_exits: tuple[Vec3, ...]
    y_track: int = 4


class BackplaneRouter:
    """Multi-floor zero-crosstalk PCB backplane supporting single- and two-sided layouts."""

    def __init__(
        self,
        module: Module,
        *,
        z_south_edge: int,
        z_north_edge: int | None = None,
        y_base: int = 0,
        col_clearance: int = 3,
        track_x_gap: int = 4,
        pack_tracks: bool = True,
        track_floors: int = 1,
    ) -> None:
        if col_clearance < 2:
            raise ValueError("col_clearance must be at least 2 to prevent dust coupling")
        if track_x_gap < 4:
            raise ValueError("track_x_gap must be at least 4 to isolate shared X-tracks")
        if track_floors < 1:
            raise ValueError("track_floors must be at least 1")
        if z_north_edge is not None and z_south_edge - z_north_edge < (10 if track_floors > 1 else 8):
            raise ValueError("Two-sided backplane corridor depth is too shallow")
        self.module = module
        self.z_south_edge = z_south_edge
        self.z_north_edge = z_north_edge
        self.track_floors = track_floors
        self.z_pitch = 6 if track_floors > 1 else 4
        self.y_src = y_base
        self.y_track = y_base + 4
        self.y_dst = y_base + 4 + 4 * track_floors
        self.col_clearance = col_clearance
        self.track_x_gap = track_x_gap
        self.pack_tracks = pack_tracks
        # Per-track occupied X intervals (inclusive): list of (x_lo, x_hi)
        self._track_intervals: list[list[tuple[int, int]]] = []
        self._exclusive_tracks: set[int] = set()
        self._used_x: set[int] = set()
        self.nets: dict[str, BackplaneNet] = {}

    def _x_available(self, x: int) -> bool:
        for dx in range(-(self.col_clearance - 1), self.col_clearance):
            if (x + dx) in self._used_x:
                return False
        return True

    def is_x_available(self, x: int) -> bool:
        """Return True if column ``x`` satisfies clearance from all reserved columns."""
        return self._x_available(x)

    def reserve_x(self, x: int) -> int:
        """Reserve an exact X column, raising ValueError if within clearance of another column."""
        if not self._x_available(x):
            raise ValueError(
                f"X column {x} conflicts with an already-reserved backplane column"
            )
        self._used_x.add(x)
        return x

    def alloc_x_east(self, min_x: int) -> int:
        """Allocate and reserve the smallest X column >= ``min_x`` respecting clearance."""
        x = min_x
        while not self._x_available(x):
            x += 1
        self._used_x.add(x)
        return x

    def alloc_x_west(self, max_x: int) -> int:
        """Allocate and reserve the largest X column <= ``max_x`` respecting clearance."""
        x = max_x
        while not self._x_available(x):
            x -= 1
        self._used_x.add(x)
        return x

    def alloc_x_near(self, target_x: int) -> int:
        """Allocate and reserve the nearest X column to ``target_x`` respecting clearance."""
        if self._x_available(target_x):
            self._used_x.add(target_x)
            return target_x
        offset = 1
        while True:
            for cand in (target_x + offset, target_x - offset):
                if self._x_available(cand):
                    self._used_x.add(cand)
                    return cand
            offset += 1

    @property
    def num_tracks(self) -> int:
        """Number of logical X-tracks currently allocated across all floors."""
        return len(self._track_intervals)

    @property
    def num_groups(self) -> int:
        """Number of Z track groups currently allocated."""
        if not self._track_intervals:
            return 0
        return (len(self._track_intervals) + self.track_floors - 1) // self.track_floors

    @property
    def min_z(self) -> int:
        """Northmost Z coordinate currently used by any track group."""
        if not self._track_intervals:
            return self.z_south_edge
        return self.z_south_edge - self.z_pitch * self.num_groups

    def _alloc_track(self, x_lo: int, x_hi: int, *, exclusive: bool) -> int:
        gap = self.track_x_gap
        if self.pack_tracks and not exclusive:
            for idx, spans in enumerate(self._track_intervals):
                if idx in self._exclusive_tracks:
                    continue
                if all((x_hi + gap <= s_lo) or (s_hi + gap <= x_lo) for s_lo, s_hi in spans):
                    spans.append((x_lo, x_hi))
                    return idx
        idx = len(self._track_intervals)
        self._track_intervals.append([(x_lo, x_hi)])
        if exclusive:
            self._exclusive_tracks.add(idx)
        return idx

    def add_net(
        self,
        name: str,
        *,
        src_x: int,
        dst_xs: list[int] | tuple[int, ...],
        src_side: str = "south",
        dst_sides: list[str] | tuple[str, ...] | None = None,
        reserve: bool = False,
        exclusive_track: bool = False,
    ) -> BackplaneNet:
        """Route one 1-to-many net from ``src_x`` (y_src) to all ``dst_xs`` (y_dst).

        ``src_side`` and each entry of ``dst_sides`` must be ``"south"`` or ``"north"``
        (``"north"`` requires ``z_north_edge`` to be configured on the router).
        """
        if not dst_xs:
            raise ValueError(f"Net {name!r} must have at least one destination")
        if name in self.nets:
            raise ValueError(f"Duplicate backplane net name {name!r}")
        if src_side not in ("south", "north"):
            raise ValueError(f"Invalid src_side {src_side!r}")
        sides = (
            ["south"] * len(dst_xs)
            if dst_sides is None
            else list(dst_sides)
        )
        if len(sides) != len(dst_xs) or any(s not in ("south", "north") for s in sides):
            raise ValueError("dst_sides must match dst_xs length with 'south' or 'north'")
        if (src_side == "north" or "north" in sides) and self.z_north_edge is None:
            raise ValueError("Using side='north' requires z_north_edge to be set")

        if reserve:
            self.reserve_x(src_x)
            for xd in dst_xs:
                self.reserve_x(xd)

        x_lo = min(src_x, min(dst_xs))
        x_hi = max(src_x, max(dst_xs))
        track_idx = self._alloc_track(x_lo, x_hi, exclusive=exclusive_track)
        group_idx = track_idx // self.track_floors
        floor_idx = track_idx % self.track_floors

        z_base = self.z_south_edge - self.z_pitch - self.z_pitch * group_idx
        if self.track_floors == 1:
            z_src = z_base
            z_track = z_base
            z_dst = z_base + 2
        else:
            z_src = z_base
            z_track = z_base + 2
            z_dst = z_base + 4

        if self.z_north_edge is not None and z_src < self.z_north_edge + 4:
            raise ValueError(
                f"Backplane overflow: group {group_idx} at z={z_src} exceeds "
                f"z_north_edge + 4 ({self.z_north_edge + 4}); increase corridor depth"
            )

        m = self.module
        net_id = f"bp_{name}"
        ys = self.y_src
        yt = self.y_track + 4 * floor_idx
        yd = self.y_dst
        z_s = self.z_south_edge
        z_n = self.z_north_edge

        # 1. Layer 0 (y_src): Source stub into 0->yt torch tower at (src_x, ys..yt, z_src).
        if src_side == "south":
            src_entry = Vec3(src_x, ys, z_s)
            m.set_block((src_x, ys - 1, z_s), Block.solid(), allow_shared_solid=True)
            m.set_block((src_x, ys, z_s), Block.repeater(Direction.NORTH, delay=1), net=net_id)
            run_len = (z_s - 1) - (z_src + 2)
            if run_len >= 0:
                route_straight(
                    m,
                    (src_x, ys, z_s - 1),
                    Direction.NORTH,
                    run_len,
                    repeater_interval=10,
                    net=net_id,
                )
            m.set_block((src_x, ys - 1, z_src + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((src_x, ys, z_src + 1), Block.repeater(Direction.NORTH, delay=1), net=net_id)
        else:
            assert z_n is not None
            src_entry = Vec3(src_x, ys, z_n)
            m.set_block((src_x, ys - 1, z_n), Block.solid(), allow_shared_solid=True)
            m.set_block((src_x, ys, z_n), Block.repeater(Direction.SOUTH, delay=1), net=net_id)
            run_len = (z_src - 2) - (z_n + 1)
            if run_len >= 0:
                route_straight(
                    m,
                    (src_x, ys, z_n + 1),
                    Direction.SOUTH,
                    run_len,
                    repeater_interval=10,
                    net=net_id,
                )
            m.set_block((src_x, ys - 1, z_src - 1), Block.solid(), allow_shared_solid=True)
            m.set_block((src_x, ys, z_src - 1), Block.repeater(Direction.SOUTH, delay=1), net=net_id)

        # Up-Via 0->yt: 1x1 non-inverting torch tower at (src_x, ys..yt, z_src).
        m.set_block((src_x, ys, z_src), Block.solid(), net=net_id)
        for y_cur in range(ys, yt, 2):
            m.set_block((src_x, y_cur + 1, z_src), Block.torch(Direction.DOWN), net=net_id)
            m.set_block((src_x, y_cur + 2, z_src), Block.solid(), net=net_id)

        # In multi-floor mode, bridge South from src tower (z_src) to isolated X-track row (z_track).
        if self.track_floors > 1:
            m.set_block((src_x, yt - 1, z_src + 1), Block.glass())
            m.set_block((src_x, yt, z_src + 1), Block.repeater(Direction.SOUTH, delay=1), net=net_id)
            m.set_block((src_x, yt, z_track), Block.solid(), net=net_id)

        # 2. Floor yt: East and/or West horizontal X-track along z = z_track.
        dst_set = set(dst_xs)
        east_dsts = [xd for xd in dst_xs if xd > src_x]
        west_dsts = [xd for xd in dst_xs if xd < src_x]

        if east_dsts:
            max_e = max(east_dsts)
            m.set_block((src_x + 1, yt - 1, z_track), Block.glass())
            m.set_block((src_x + 1, yt, z_track), Block.repeater(Direction.EAST, delay=1), net=net_id)
            dist = 0
            for x in range(src_x + 2, max_e + 1):
                m.set_block((x, yt - 1, z_track), Block.glass())
                if x not in dst_set and dist >= 8 and x < max_e:
                    m.set_block((x, yt, z_track), Block.repeater(Direction.EAST, delay=1), net=net_id)
                    dist = 0
                else:
                    m.set_block((x, yt, z_track), Block.dust(), net=net_id)
                    dist += 1

        if west_dsts:
            min_w = min(west_dsts)
            m.set_block((src_x - 1, yt - 1, z_track), Block.glass())
            m.set_block((src_x - 1, yt, z_track), Block.repeater(Direction.WEST, delay=1), net=net_id)
            dist = 0
            for x in range(src_x - 2, min_w - 1, -1):
                m.set_block((x, yt - 1, z_track), Block.glass())
                if x not in dst_set and dist >= 8 and x > min_w:
                    m.set_block((x, yt, z_track), Block.repeater(Direction.WEST, delay=1), net=net_id)
                    dist = 0
                else:
                    m.set_block((x, yt, z_track), Block.dust(), net=net_id)
                    dist += 1

        # 3. Up-Via yt->yd + Top Layer (y_dst): Destination stubs exiting South or North.
        exits: list[Vec3] = []
        for xd, side in zip(dst_xs, sides):
            m.set_block((xd, yt - 1, z_track + 1), Block.glass())
            m.set_block((xd, yt, z_track + 1), Block.repeater(Direction.SOUTH, delay=1), net=net_id)
            m.set_block((xd, yt, z_dst), Block.solid(), net=net_id)
            for y_cur in range(yt, yd, 2):
                m.set_block((xd, y_cur + 1, z_dst), Block.torch(Direction.DOWN), net=net_id)
                m.set_block((xd, y_cur + 2, z_dst), Block.solid(), net=net_id)

            if side == "south":
                m.set_block((xd, yd - 1, z_dst + 1), Block.glass())
                m.set_block((xd, yd, z_dst + 1), Block.repeater(Direction.SOUTH, delay=1), net=net_id)
                if z_s == z_dst + 2:
                    m.set_block((xd, yd - 1, z_s), Block.glass())
                    m.set_block((xd, yd, z_s), Block.dust(), net=net_id)
                else:
                    mid_len = (z_s - 1) - (z_dst + 2)
                    if mid_len >= 0:
                        route_straight(
                            m,
                            (xd, yd, z_dst + 2),
                            Direction.SOUTH,
                            mid_len,
                            support=Block.glass(),
                            repeater_interval=10,
                            net=net_id,
                        )
                    m.set_block((xd, yd - 1, z_s), Block.glass())
                    m.set_block((xd, yd, z_s), Block.repeater(Direction.SOUTH, delay=1), net=net_id)
                exits.append(Vec3(xd, yd, z_s))
            else:
                assert z_n is not None
                m.set_block((xd, yd - 1, z_dst - 1), Block.glass())
                m.set_block((xd, yd, z_dst - 1), Block.repeater(Direction.NORTH, delay=1), net=net_id)
                if z_n == z_dst - 2:
                    m.set_block((xd, yd - 1, z_n), Block.glass())
                    m.set_block((xd, yd, z_n), Block.dust(), net=net_id)
                else:
                    mid_len = (z_dst - 2) - (z_n + 1)
                    if mid_len >= 0:
                        route_straight(
                            m,
                            (xd, yd, z_dst - 2),
                            Direction.NORTH,
                            mid_len,
                            support=Block.glass(),
                            repeater_interval=10,
                            net=net_id,
                        )
                    m.set_block((xd, yd - 1, z_n), Block.glass())
                    m.set_block((xd, yd, z_n), Block.repeater(Direction.NORTH, delay=1), net=net_id)
                exits.append(Vec3(xd, yd, z_n))

        result = BackplaneNet(
            name=name,
            net_id=net_id,
            z_track=z_track,
            src_entry=src_entry,
            dst_exits=tuple(exits),
            y_track=yt,
        )
        self.nets[name] = result
        return result

    def route_packed(
        self,
        specs: list[tuple[str, int, list[int], str, list[str] | None, bool]],
    ) -> dict[str, BackplaneNet]:
        """Route a batch of nets using Left-Edge interval packing across all floors.

        Each tuple in ``specs`` is ``(name, src_x, dst_xs, src_side, dst_sides, exclusive)``.
        Exclusive nets (such as ``clk``) are routed first on lowest track indices,
        followed by remaining nets sorted by ``(min_x, -(max_x - min_x))``.
        """
        excl = [s for s in specs if s[5]]
        normal = [s for s in specs if not s[5]]
        normal.sort(key=lambda s: (min(s[1], min(s[2])), -(max(s[1], max(s[2])) - min(s[1], min(s[2])))))

        routed: dict[str, BackplaneNet] = {}
        for name, src_x, dst_xs, src_side, dst_sides, is_excl in excl + normal:
            routed[name] = self.add_net(
                name,
                src_x=src_x,
                dst_xs=dst_xs,
                src_side=src_side,
                dst_sides=dst_sides,
                reserve=False,
                exclusive_track=is_excl,
            )
        return routed
