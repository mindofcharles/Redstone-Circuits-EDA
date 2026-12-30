"""Hierarchical three-dimensional Redstone module system with collision checks."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from rsceda.hdl.crosstalk import CrosstalkError, CrosstalkIssue, check_crosstalk
from rsceda.sim.types import Block, BlockType, Direction, Vec3, as_vec3
from rsceda.sim.world import World


class PortDirection(Enum):
    """Logical direction of a module port or bus."""

    INPUT = "input"
    OUTPUT = "output"
    INOUT = "inout"


@dataclass(frozen=True)
class Port:
    """Named single-pin terminal exposed on a Module."""

    name: str
    pos: Vec3
    direction: PortDirection
    signal_dir: Direction | None = None

    def transformed(
        self,
        *,
        rot_cw: int = 0,
        mirror_x: bool = False,
        mirror_z: bool = False,
        origin: Vec3 = Vec3(0, 0, 0),
    ) -> Port:
        sig = self.signal_dir
        if sig is not None:
            if mirror_x:
                sig = sig.mirror_x()
            if mirror_z:
                sig = sig.mirror_z()
            sig = sig.rotate_cw(rot_cw)
        return Port(
            name=self.name,
            pos=self.pos.transform(
                rot_cw=rot_cw, mirror_x=mirror_x, mirror_z=mirror_z, origin=origin
            ),
            direction=self.direction,
            signal_dir=sig,
        )


@dataclass(frozen=True)
class Bus:
    """Named multi-bit terminal exposed on a Module (LSB-first ordering)."""

    name: str
    positions: tuple[Vec3, ...]
    direction: PortDirection
    signal_dir: Direction | None = None
    signal_dirs: tuple[Direction, ...] | None = None

    @property
    def width(self) -> int:
        return len(self.positions)

    def bit(self, index: int) -> Vec3:
        return self.positions[index]

    def bit_signal_dir(self, index: int) -> Direction | None:
        """Return the per-bit signal direction, falling back to the uniform bus direction."""
        if self.signal_dirs is not None:
            return self.signal_dirs[index]
        return self.signal_dir

    def transformed(
        self,
        *,
        rot_cw: int = 0,
        mirror_x: bool = False,
        mirror_z: bool = False,
        origin: Vec3 = Vec3(0, 0, 0),
    ) -> Bus:
        def _xform_dir(d: Direction | None) -> Direction | None:
            if d is None:
                return None
            if mirror_x:
                d = d.mirror_x()
            if mirror_z:
                d = d.mirror_z()
            return d.rotate_cw(rot_cw)

        sig = _xform_dir(self.signal_dir)
        sigs = (
            tuple(_xform_dir(d) for d in self.signal_dirs)  # type: ignore[misc]
            if self.signal_dirs is not None
            else None
        )
        return Bus(
            name=self.name,
            positions=tuple(
                p.transform(
                    rot_cw=rot_cw,
                    mirror_x=mirror_x,
                    mirror_z=mirror_z,
                    origin=origin,
                )
                for p in self.positions
            ),
            direction=self.direction,
            signal_dir=sig,
            signal_dirs=sigs,
        )


class CollisionError(ValueError):
    """Raised when two non-compatible blocks occupy the same coordinate."""

    def __init__(
        self,
        pos: Vec3,
        existing_block: Block,
        new_block: Block,
        existing_owner: str | None = None,
        new_owner: str | None = None,
    ) -> None:
        self.pos = pos
        self.existing_block = existing_block
        self.new_block = new_block
        self.existing_owner = existing_owner
        self.new_owner = new_owner
        super().__init__(
            f"Block collision at {pos}: existing {existing_block.kind.value} "
            f"(owner={existing_owner!r}) vs new {new_block.kind.value} (owner={new_owner!r})"
        )


@dataclass(frozen=True)
class PlacedInstance:
    """Handle to a submodule placed inside a parent Module, with transformed ports."""

    name: str
    module_name: str
    origin: Vec3
    rot_cw: int
    mirror_x: bool
    mirror_z: bool
    ports: dict[str, Port]
    buses: dict[str, Bus]
    lo: Vec3 | None = None
    hi: Vec3 | None = None

    def port(self, name: str) -> Port:
        return self.ports[name]

    def port_pos(self, name: str) -> Vec3:
        return self.ports[name].pos

    def bus(self, name: str) -> Bus:
        return self.buses[name]

    def bus_positions(self, name: str) -> tuple[Vec3, ...]:
        return self.buses[name].positions

    def bounds(self) -> tuple[Vec3, Vec3]:
        if self.lo is None or self.hi is None:
            raise ValueError(f"PlacedInstance {self.name!r} has no blocks")
        return self.lo, self.hi


class Module:
    """Reusable three-dimensional Redstone blueprint with ports, buses, and submodules."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._blocks: dict[Vec3, Block] = {}
        self._owners: dict[Vec3, str] = {}
        self._nets: dict[Vec3, str] = {}
        self._ports: dict[str, Port] = {}
        self._buses: dict[str, Bus] = {}
        self._instances: dict[str, PlacedInstance] = {}
        self._allowed_net_pairs: set[frozenset[str]] = set()

    def __len__(self) -> int:
        return len(self._blocks)

    @property
    def ports(self) -> dict[str, Port]:
        return dict(self._ports)

    @property
    def buses(self) -> dict[str, Bus]:
        return dict(self._buses)

    @property
    def instances(self) -> dict[str, PlacedInstance]:
        return dict(self._instances)

    def get_block(self, pos: Vec3 | tuple[int, int, int]) -> Block:
        return self._blocks.get(as_vec3(pos), Block.air())

    def set_block(
        self,
        pos: Vec3 | tuple[int, int, int],
        block: Block,
        *,
        net: str | None = None,
        owner: str | None = None,
        allow_overwrite: bool = False,
        allow_shared_solid: bool = False,
    ) -> None:
        """Place a block into this module, enforcing collision checks by default."""
        v = as_vec3(pos)
        if block.kind is BlockType.AIR:
            self._blocks.pop(v, None)
            self._owners.pop(v, None)
            self._nets.pop(v, None)
            return

        existing = self._blocks.get(v)
        if existing is not None and not allow_overwrite:
            if (
                allow_shared_solid
                and existing.kind is BlockType.SOLID
                and block.kind is BlockType.SOLID
            ):
                if net is not None and v not in self._nets:
                    self._nets[v] = net
                return
            raise CollisionError(
                pos=v,
                existing_block=existing,
                new_block=block,
                existing_owner=self._owners.get(v),
                new_owner=owner or self.name,
            )

        self._blocks[v] = block
        self._owners[v] = owner if owner is not None else self.name
        if net is not None:
            self._nets[v] = net
        elif allow_overwrite:
            self._nets.pop(v, None)

    def fill(
        self,
        start: Vec3 | tuple[int, int, int],
        end: Vec3 | tuple[int, int, int],
        block: Block,
        *,
        net: str | None = None,
        allow_overwrite: bool = False,
        allow_shared_solid: bool = False,
    ) -> None:
        """Fill an inclusive axis-aligned box from start to end with block."""
        s = as_vec3(start)
        e = as_vec3(end)
        x0, x1 = min(s.x, e.x), max(s.x, e.x)
        y0, y1 = min(s.y, e.y), max(s.y, e.y)
        z0, z1 = min(s.z, e.z), max(s.z, e.z)
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                for z in range(z0, z1 + 1):
                    self.set_block(
                        Vec3(x, y, z),
                        block,
                        net=net,
                        allow_overwrite=allow_overwrite,
                        allow_shared_solid=allow_shared_solid,
                    )

    def add_port(
        self,
        name: str,
        pos: Vec3 | tuple[int, int, int],
        direction: PortDirection,
        *,
        signal_dir: Direction | None = None,
    ) -> Port:
        """Register a named single-pin port on this module."""
        if name in self._ports or name in self._buses:
            raise ValueError(f"Duplicate port or bus name {name!r} in module {self.name!r}")
        port = Port(
            name=name,
            pos=as_vec3(pos),
            direction=direction,
            signal_dir=signal_dir,
        )
        self._ports[name] = port
        return port

    def add_bus(
        self,
        name: str,
        positions: list[Vec3 | tuple[int, int, int]] | tuple[Vec3 | tuple[int, int, int], ...],
        direction: PortDirection,
        *,
        signal_dir: Direction | None = None,
        signal_dirs: list[Direction] | tuple[Direction, ...] | None = None,
    ) -> Bus:
        """Register a named multi-bit LSB-first bus on this module."""
        if name in self._ports or name in self._buses:
            raise ValueError(f"Duplicate port or bus name {name!r} in module {self.name!r}")
        if not positions:
            raise ValueError(f"Bus {name!r} must contain at least one bit position")
        sdirs_t: tuple[Direction, ...] | None = None
        if signal_dirs is not None:
            sdirs_t = tuple(signal_dirs)
            if len(sdirs_t) != len(positions):
                raise ValueError(
                    f"Bus {name!r} signal_dirs length ({len(sdirs_t)}) must match positions ({len(positions)})"
                )
            if signal_dir is None and len(set(sdirs_t)) == 1:
                signal_dir = sdirs_t[0]
        bus = Bus(
            name=name,
            positions=tuple(as_vec3(p) for p in positions),
            direction=direction,
            signal_dir=signal_dir,
            signal_dirs=sdirs_t,
        )
        self._buses[name] = bus
        return bus

    def allow_net_coupling(self, net_a: str, net_b: str) -> None:
        """Explicitly permit electrical coupling between net_a and net_b."""
        if net_a != net_b:
            self._allowed_net_pairs.add(frozenset((net_a, net_b)))

    def bounds(self) -> tuple[Vec3, Vec3] | None:
        """Return (min_corner, max_corner) of blocks in this module, or None if empty."""
        if not self._blocks:
            return None
        xs = [p.x for p in self._blocks]
        ys = [p.y for p in self._blocks]
        zs = [p.z for p in self._blocks]
        return Vec3(min(xs), min(ys), min(zs)), Vec3(max(xs), max(ys), max(zs))

    def place(
        self,
        submodule: Module,
        *,
        at: Vec3 | tuple[int, int, int] = (0, 0, 0),
        rot_cw: int = 0,
        mirror_x: bool = False,
        mirror_z: bool = False,
        name: str | None = None,
        allow_shared_solid: bool = False,
        allow_overwrite: bool = False,
        net_prefix: str | None = None,
    ) -> PlacedInstance:
        """Instantiate a submodule into this module with rigid transformation."""
        inst_name = name or f"{submodule.name}_{len(self._instances)}"
        if inst_name in self._instances:
            raise ValueError(
                f"Duplicate instance name {inst_name!r} in module {self.name!r}"
            )
        origin = as_vec3(at)
        prefix = net_prefix if net_prefix is not None else inst_name

        staged: list[tuple[Vec3, Block, str, str | None]] = []
        for local_pos in sorted(submodule._blocks):
            local_block = submodule._blocks[local_pos]
            world_pos = local_pos.transform(
                rot_cw=rot_cw,
                mirror_x=mirror_x,
                mirror_z=mirror_z,
                origin=origin,
            )
            world_block = local_block.transformed(
                rot_cw=rot_cw,
                mirror_x=mirror_x,
                mirror_z=mirror_z,
            )
            sub_owner = submodule._owners.get(local_pos, submodule.name)
            full_owner = f"{inst_name}/{sub_owner}" if sub_owner != submodule.name else inst_name
            sub_net = submodule._nets.get(local_pos)
            full_net = f"{prefix}.{sub_net}" if sub_net is not None else None

            existing = self._blocks.get(world_pos)
            if existing is not None and not allow_overwrite:
                if not (
                    allow_shared_solid
                    and existing.kind is BlockType.SOLID
                    and world_block.kind is BlockType.SOLID
                ):
                    raise CollisionError(
                        pos=world_pos,
                        existing_block=existing,
                        new_block=world_block,
                        existing_owner=self._owners.get(world_pos),
                        new_owner=full_owner,
                    )
            staged.append((world_pos, world_block, full_owner, full_net))

        for world_pos, world_block, full_owner, full_net in staged:
            self.set_block(
                world_pos,
                world_block,
                owner=full_owner,
                net=full_net,
                allow_overwrite=allow_overwrite,
                allow_shared_solid=allow_shared_solid,
            )

        for pair in submodule._allowed_net_pairs:
            a, b = tuple(pair)
            self._allowed_net_pairs.add(frozenset((f"{prefix}.{a}", f"{prefix}.{b}")))

        transformed_ports = {
            pname: port.transformed(
                rot_cw=rot_cw,
                mirror_x=mirror_x,
                mirror_z=mirror_z,
                origin=origin,
            )
            for pname, port in submodule._ports.items()
        }
        transformed_buses = {
            bname: bus.transformed(
                rot_cw=rot_cw,
                mirror_x=mirror_x,
                mirror_z=mirror_z,
                origin=origin,
            )
            for bname, bus in submodule._buses.items()
        }

        if staged:
            inst_lo = Vec3(
                min(p.x for p, _, _, _ in staged),
                min(p.y for p, _, _, _ in staged),
                min(p.z for p, _, _, _ in staged),
            )
            inst_hi = Vec3(
                max(p.x for p, _, _, _ in staged),
                max(p.y for p, _, _, _ in staged),
                max(p.z for p, _, _, _ in staged),
            )
        else:
            inst_lo = None
            inst_hi = None

        instance = PlacedInstance(
            name=inst_name,
            module_name=submodule.name,
            origin=origin,
            rot_cw=rot_cw % 4,
            mirror_x=mirror_x,
            mirror_z=mirror_z,
            ports=transformed_ports,
            buses=transformed_buses,
            lo=inst_lo,
            hi=inst_hi,
        )
        self._instances[inst_name] = instance
        return instance

    def clone(self, name: str | None = None) -> Module:
        """Return an independent copy of this module including blocks, nets, ports, and instances."""
        cloned = Module(self.name if name is None else name)
        cloned._blocks = dict(self._blocks)
        cloned._owners = dict(self._owners)
        cloned._nets = dict(self._nets)
        cloned._ports = dict(self._ports)
        cloned._buses = dict(self._buses)
        cloned._instances = {
            iname: PlacedInstance(
                name=inst.name,
                module_name=inst.module_name,
                origin=inst.origin,
                rot_cw=inst.rot_cw,
                mirror_x=inst.mirror_x,
                mirror_z=inst.mirror_z,
                ports=dict(inst.ports),
                buses=dict(inst.buses),
                lo=inst.lo,
                hi=inst.hi,
            )
            for iname, inst in self._instances.items()
        }
        cloned._allowed_net_pairs = set(self._allowed_net_pairs)
        return cloned

    def to_world(
        self,
        *,
        validate: bool = True,
        verify_crosstalk: bool = False,
    ) -> World:
        """Materialize this module into a World, optionally running checks."""
        world = World()
        world._blocks = dict(self._blocks)
        world._owners = dict(self._owners)
        world._nets = dict(self._nets)
        if validate:
            world.validate()
        if verify_crosstalk:
            issues = check_crosstalk(world, allowed_pairs=self._allowed_net_pairs)
            if issues:
                raise CrosstalkError(issues)
        return world


__all__ = [
    "Bus",
    "CollisionError",
    "CrosstalkError",
    "CrosstalkIssue",
    "Module",
    "PlacedInstance",
    "Port",
    "PortDirection",
    "check_crosstalk",
]
