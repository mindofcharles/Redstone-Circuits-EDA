"""Compact 3D vertical West-flank scalar spine router for bit-sliced v2 processors."""

from __future__ import annotations

from dataclasses import dataclass, field

from rsceda.hdl.module import Module
from rsceda.sim.types import Block, Direction, Vec3


def _floor_for(y: int) -> Block:
    return Block.solid() if y <= 0 else Block.glass()


def _route_x(m: Module, *, y: int, z: int, x0: int, x1: int, net: str) -> None:
    """Route straight along X at ``(y, z)`` from ``x0`` to ``x1`` inclusive."""
    fl = _floor_for(y)
    step = 1 if x1 >= x0 else -1
    hdir = Direction.EAST if step > 0 else Direction.WEST
    dist = 0
    x = x0
    while True:
        m.set_block((x, y - 1, z), fl, allow_shared_solid=True)
        if x != x0 and x != x1 and dist >= 9:
            m.set_block((x, y, z), Block.repeater(hdir, delay=1), net=net)
            dist = 0
        else:
            m.set_block((x, y, z), Block.dust(), net=net)
            dist += 1
        if x == x1:
            break
        x += step


def _route_z(
    m: Module,
    *,
    x: int,
    y: int,
    z0: int,
    z1: int,
    net: str,
    avoid_rep_zs: set[int] | None = None,
) -> None:
    """Route straight along Z at ``(x, y)`` from ``z0`` to ``z1`` inclusive."""
    fl = _floor_for(y)
    avoid = avoid_rep_zs or set()
    step = 1 if z1 >= z0 else -1
    zdir = Direction.SOUTH if step > 0 else Direction.NORTH
    dist = 0
    z = z0
    while True:
        m.set_block((x, y - 1, z), fl, allow_shared_solid=True)
        if z != z0 and z != z1 and z not in avoid and dist >= 9:
            m.set_block((x, y, z), Block.repeater(zdir, delay=1), net=net)
            dist = 0
        else:
            m.set_block((x, y, z), Block.dust(), net=net)
            dist += 1
        if z == z1:
            break
        z += step


def place_vertical_shift_x(
    m: Module,
    *,
    x0: int,
    y0: int,
    y1: int,
    z: int,
    x_dir: int,
    net: str,
) -> int:
    """Transition a single wire from ``(x0, y0, z)`` to ``(x_end, y1, z)`` moving in ``x_dir`` (``+1`` or ``-1``).

    Uses a 0..3-step glass/solid ramp to make ``(y1 - y_mid) % 4 == 0``, followed by a
    1x1 non-inverting torch tower (going UP) or a 1x2 non-inverting torch down-ladder
    (occupying ``z`` and ``z + 1`` when going DOWN).

    Returns ``x_end`` where the exit ``REPEATER`` (facing EAST/WEST along ``x_dir``) is placed!
    """
    hdir = Direction.EAST if x_dir > 0 else Direction.WEST
    x = x0
    y = y0

    if y1 == y0:
        m.set_block((x, y - 1, z), _floor_for(y), allow_shared_solid=True)
        m.set_block((x, y, z), Block.repeater(hdir, delay=1), net=net)
        return x

    if y1 > y0:
        rem = (y1 - y0) % 4
        # Always start with DUST at x0 before climbing (repeaters cannot climb diagonally!)
        if rem > 0:
            m.set_block((x, y - 1, z), _floor_for(y), allow_shared_solid=True)
            m.set_block((x, y, z), Block.dust(), net=net)
            for _ in range(rem):
                x += x_dir
                y += 1
                m.set_block((x, y - 1, z), Block.glass())
                m.set_block((x, y, z), Block.dust(), net=net)
            x += x_dir
        if y1 > y:
            m.set_block((x, y - 1, z), _floor_for(y), allow_shared_solid=True)
            m.set_block((x, y, z), Block.repeater(hdir, delay=1), net=net)
            x += x_dir
            m.set_block((x, y, z), Block.solid(), net=net)
            for yt in range(y + 1, y1, 2):
                m.set_block((x, yt, z), Block.torch(Direction.DOWN), net=net)
                m.set_block((x, yt + 1, z), Block.solid(), net=net)
            x += x_dir
        m.set_block((x, y1 - 1, z), _floor_for(y1), allow_shared_solid=True)
        m.set_block((x, y1, z), Block.repeater(hdir, delay=1), net=net)
        return x

    # Going DOWN (y1 < y0)
    rem = (y0 - y1) % 4
    if rem > 0:
        m.set_block((x, y - 1, z), Block.solid(), net=net, allow_shared_solid=True)
        m.set_block((x, y, z), Block.dust(), net=net)
        for s in range(rem):
            x += x_dir
            y -= 1
            is_last = s == rem - 1
            m.set_block(
                (x, y - 1, z),
                _floor_for(y) if is_last else Block.solid(),
                net=None if is_last else net,
                allow_shared_solid=True,
            )
            m.set_block((x, y, z), Block.dust(), net=net)
        x += x_dir

    if y > y1:
        inv_net = f"{net}_dn_{x}_{z}"
        m.allow_net_coupling(net, inv_net)
        m.set_block((x, y - 1, z), _floor_for(y), allow_shared_solid=True)
        m.set_block((x, y, z), Block.repeater(hdir, delay=1), net=net)
        x += x_dir
        m.set_block((x, y, z), Block.solid(), net=net)
        for ys in range(y, y1, -4):
            m.set_block((x, ys, z + 1), Block.torch(Direction.NORTH), net=inv_net)
            m.set_block((x, ys - 1, z + 1), Block.dust(), net=inv_net)
            m.set_block((x, ys - 2, z + 1), Block.solid(), net=inv_net)
            m.set_block((x, ys - 2, z), Block.torch(Direction.SOUTH), net=net)
            m.set_block((x, ys - 3, z), Block.dust(), net=net)
            m.set_block((x, ys - 4, z), Block.solid(), net=net)
        x += x_dir
    m.set_block((x, y1 - 1, z), _floor_for(y1), allow_shared_solid=True)
    m.set_block((x, y1, z), Block.repeater(hdir, delay=1), net=net)
    return x


@dataclass
class _SpineNet:
    name: str
    col: int
    floor: int
    src_z: int | None = None
    src_pin: Vec3 | None = None
    src_mod_net: str = ""
    dests: list[tuple[int, Vec3, str]] = field(default_factory=list)


class WestSpineRouter:
    """3D vertical West-flank scalar router (``col_pitch=3, y_pitch=4``).

    Spines run purely North-South at ``x = x_east - 2 - 3*col``, ``y = y_base + 4*floor``.
    East-West bridges run at ``y = y_base + 4*floor + 2`` on exclusive Z slots per floor,
    connecting to a vertical transition zone ``x = x_east + 1 .. x_east + 6`` that shifts
    each signal to its exact target ``y_pin`` before exiting East toward the modules!

    This guarantees zero collision and zero crosstalk across arbitrarily many decks.
    """

    def __init__(
        self,
        m: Module,
        *,
        x_east: int,
        y_base: int = 0,
        n_cols: int = 4,
    ) -> None:
        self.m = m
        self.x_east = x_east
        self.y_base = y_base
        self.n_cols = n_cols
        self._nets: dict[str, _SpineNet] = {}
        self._used_bridge_z: dict[int, set[int]] = {}
        self._used_elev_z: set[int] = set()

    def _get_or_alloc_net(self, name: str) -> _SpineNet:
        if name not in self._nets:
            idx = len(self._nets)
            col = idx % self.n_cols
            floor = idx // self.n_cols
            self._nets[name] = _SpineNet(name=name, col=col, floor=floor)
        return self._nets[name]

    def _alloc_z(
        self,
        floor: int,
        preferred_z: int,
        *,
        z_min: int | None = None,
        z_max: int | None = None,
    ) -> int:
        """Allocate a Z slot (occupying ``z .. z+1``, keeping ``z-1`` and ``z+2`` clear) globally on elevator & floor."""
        used_f = self._used_bridge_z.setdefault(floor, set())
        for delta in range(0, 400):
            cands = (preferred_z,) if delta == 0 else (preferred_z + delta, preferred_z - delta)
            for cand in cands:
                if z_min is not None and cand < z_min:
                    continue
                if z_max is not None and cand > z_max:
                    continue
                needed = {cand - 1, cand, cand + 1, cand + 2}
                if not (needed & used_f) and not (needed & self._used_elev_z):
                    used_f.update({cand, cand + 1})
                    self._used_elev_z.update({cand, cand + 1})
                    return cand
        raise RuntimeError(
            f"WestSpineRouter: no free Z slot near {preferred_z} (z_min={z_min}, z_max={z_max})"
        )

    def add_source(
        self,
        net: str,
        *,
        pos: Vec3,
        mod_net: str = "",
        z_min: int | None = None,
        z_max: int | None = None,
    ) -> Vec3:
        """Register a scalar source entering the router from the East at ``pos`` (``signal_dir=WEST``).

        Caller wires the module output pin West to ``(x_iface, pos.y, z_slot)`` where
        ``x_iface = x_east + 7`` (returned by this method!).
        """
        sn = self._get_or_alloc_net(net)
        if sn.src_z is not None:
            raise ValueError(f"Duplicate source for spine net {net!r}")
        z_slot = self._alloc_z(sn.floor, pos.z, z_min=z_min, z_max=z_max)
        sn.src_z = z_slot
        sn.src_pin = pos
        sn.src_mod_net = mod_net
        return Vec3(self.x_east + 7, pos.y, z_slot)

    def add_dest(
        self,
        net: str,
        *,
        pos: Vec3,
        mod_net: str = "",
        z_min: int | None = None,
        z_max: int | None = None,
    ) -> Vec3:
        """Register a scalar destination exiting the router East at ``(x_iface, pos.y, z_slot)``.

        Returns ``Vec3(x_iface, pos.y, z_slot)`` (``signal_dir=EAST``) from which caller
        completes the short local hop into ``pos``.
        """
        sn = self._get_or_alloc_net(net)
        z_slot = self._alloc_z(sn.floor, pos.z, z_min=z_min, z_max=z_max)
        sn.dests.append((z_slot, pos, mod_net))
        return Vec3(self.x_east + 7, pos.y, z_slot)

    def build(self) -> None:
        """Emit all spine, bridge, and vertical-elevator Redstone blocks into ``self.m``."""
        m = self.m
        x_iface = self.x_east + 7

        for sn in self._nets.values():
            if sn.src_z is None or sn.src_pin is None:
                raise ValueError(f"Spine net {sn.name!r} has destinations but no source")
            if not sn.dests:
                continue

            rnet = f"sp_{sn.name}"
            if sn.src_mod_net:
                m.allow_net_coupling(sn.src_mod_net, rnet)
            xc = self.x_east - 2 - 3 * sn.col
            ys = self.y_base + 4 * sn.floor
            yb = ys + 2
            z_src = sn.src_z

            # 1. Source elevator: (x_iface, src_pin.y, z_src) WEST -> (x_east, yb, z_src) -> drop onto spine (xc, ys, z_src + 1)!
            x_end = place_vertical_shift_x(
                m,
                x0=x_iface,
                y0=sn.src_pin.y,
                y1=yb,
                z=z_src,
                x_dir=-1,
                net=rnet,
            )
            _route_x(m, y=yb, z=z_src, x0=x_end - 1, x1=xc + 1, net=rnet)
            # Drop (xc + 1, yb, z_src) -> (xc + 1, ys + 1, z_src + 1) -> (xc, ys, z_src + 1)
            m.set_block((xc + 1, ys + 1, z_src), Block.solid(), net=rnet, allow_overwrite=True)
            m.set_block((xc + 1, ys, z_src + 1), Block.solid(), net=rnet, allow_shared_solid=True)
            m.set_block((xc + 1, ys + 1, z_src + 1), Block.dust(), net=rnet)
            m.set_block((xc, ys - 1, z_src + 1), _floor_for(ys), allow_shared_solid=True)
            m.set_block((xc, ys, z_src + 1), Block.dust(), net=rnet)

            # 2. Spine along (xc, ys, z_min .. z_max) fanning North and South from z_src + 1!
            z_in = z_src + 1
            dst_tap_zs = [zd + 1 for zd, _, _ in sn.dests]
            z_min = min(z_in, min(dst_tap_zs))
            z_max = max(z_in, max(dst_tap_zs))
            tap_set = set(dst_tap_zs) | {z_in}

            if z_max > z_in:
                m.set_block((xc, ys - 1, z_in + 1), _floor_for(ys), allow_shared_solid=True)
                if (z_in + 1) in tap_set:
                    m.set_block((xc, ys, z_in + 1), Block.dust(), net=rnet)
                else:
                    m.set_block((xc, ys, z_in + 1), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
                if z_max > z_in + 1:
                    _route_z(m, x=xc, y=ys, z0=z_in + 2, z1=z_max, net=rnet, avoid_rep_zs=tap_set)

            if z_min < z_in:
                m.set_block((xc, ys - 1, z_in - 1), _floor_for(ys), allow_shared_solid=True)
                if (z_in - 1) in tap_set:
                    m.set_block((xc, ys, z_in - 1), Block.dust(), net=rnet)
                else:
                    m.set_block((xc, ys, z_in - 1), Block.repeater(Direction.NORTH, delay=1), net=rnet)
                if z_min < z_in - 1:
                    _route_z(m, x=xc, y=ys, z0=z_in - 2, z1=z_min, net=rnet, avoid_rep_zs=tap_set)

            # 3. Destinations: 1-way glass diode UP at (xc, ys, z_dst + 1) -> bridge EAST on yb at z_dst -> elevator at z_dst -> x_iface!
            for z_dst, d_pos, d_mod_net in sn.dests:
                if d_mod_net:
                    m.allow_net_coupling(rnet, d_mod_net)
                m.set_block((xc + 1, ys, z_dst + 1), Block.glass())
                m.set_block((xc + 1, ys + 1, z_dst + 1), Block.dust(), net=rnet)
                m.set_block((xc + 1, ys + 1, z_dst), Block.glass())
                m.set_block((xc + 1, yb, z_dst), Block.dust(), net=rnet)
                m.set_block((xc + 2, yb - 1, z_dst), Block.glass())
                m.set_block((xc + 2, yb, z_dst), Block.repeater(Direction.EAST, delay=1), net=rnet)
                if self.x_east >= xc + 3:
                    _route_x(m, y=yb, z=z_dst, x0=xc + 3, x1=self.x_east, net=rnet)
                x_e_end = place_vertical_shift_x(
                    m,
                    x0=self.x_east + 1,
                    y0=yb,
                    y1=d_pos.y,
                    z=z_dst,
                    x_dir=1,
                    net=rnet,
                )
                if x_e_end < x_iface:
                    _route_x(m, y=d_pos.y, z=z_dst, x0=x_e_end + 1, x1=x_iface, net=rnet)


__all__ = ["WestSpineRouter", "place_vertical_shift_x"]
