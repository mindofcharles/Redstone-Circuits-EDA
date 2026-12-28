"""Standardized 3D Redstone standard-cell descriptor and library registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, BlockType, Direction, Vec3


@dataclass(frozen=True)
class CellPin:
    """Boundary interface pin of a 3D Redstone standard cell."""

    name: str
    pos: Vec3
    direction: PortDirection
    signal_dir: Direction
    net_name: str
    min_power: int = 1

    @property
    def is_input(self) -> bool:
        return self.direction is PortDirection.INPUT

    @property
    def is_output(self) -> bool:
        return self.direction is PortDirection.OUTPUT

    @property
    def access_pos(self) -> Vec3:
        """Adjacent exterior voxel from which the router drives (input) or reads (output)."""
        if self.is_input:
            return self.pos.offset(self.signal_dir.opposite)
        return self.pos.offset(self.signal_dir)


@dataclass(frozen=True)
class OrientedCell:
    """Pre-transformed orientation of a ``StdCell`` normalized to ``(0, 0, 0)``."""

    cell: StdCell
    rot_cw: int
    mirror_z: bool
    size: Vec3
    origin_shift: Vec3
    pins: dict[str, CellPin]
    blocks: dict[Vec3, Block]
    nets: dict[Vec3, str]
    allowed_couplings: frozenset[frozenset[str]]


class StdCell:
    """Regular, crosstalk-verified 3D Redstone standard cell with orientation cache."""

    def __init__(
        self,
        name: str,
        module: Module,
        *,
        logic_fn: Callable[[dict[str, int]], dict[str, int]] | None = None,
        pin_min_power: dict[str, int] | None = None,
        allowed_rotations: tuple[int, ...] = (0, 1, 2, 3),
        allow_mirror_z: bool = True,
    ) -> None:
        bounds = module.bounds()
        if bounds is None:
            raise ValueError(f"StdCell {name!r} module cannot be empty")
        lo, hi = bounds

        # Normalize module coordinates so lo == (0, 0, 0)
        if lo != Vec3(0, 0, 0):
            norm = Module(module.name)
            inst = norm.place(module, at=(-lo.x, -lo.y, -lo.z), name="c")
            for pname, p in module.ports.items():
                norm.add_port(pname, inst.port_pos(pname), p.direction, signal_dir=p.signal_dir)
            module = norm
            bounds = module.bounds()
            assert bounds is not None
            lo, hi = bounds

        self.name = name
        self.module = module
        self.size = Vec3(hi.x - lo.x + 1, hi.y - lo.y + 1, hi.z - lo.z + 1)
        self.logic_fn = logic_fn
        self.allowed_rotations = allowed_rotations
        self.allow_mirror_z = allow_mirror_z

        min_pw = pin_min_power or {}
        pins: dict[str, CellPin] = {}
        for pname, port in module.ports.items():
            net_name = module._nets.get(port.pos)
            if net_name is None:
                raise ValueError(f"StdCell {name!r} pin {pname!r} at {port.pos} has no net tag")
            pins[pname] = CellPin(
                name=pname,
                pos=port.pos,
                direction=port.direction,
                signal_dir=port.signal_dir,
                net_name=net_name,
                min_power=min_pw.get(pname, 1),
            )
        self.pins = pins
        self._orient_cache: dict[tuple[int, bool], OrientedCell] = {}

    @property
    def volume(self) -> int:
        return self.size.x * self.size.y * self.size.z

    @property
    def block_count(self) -> int:
        return len(self.module._blocks)

    @property
    def occupancy(self) -> float:
        return self.block_count / self.volume

    def orientations(self) -> list[tuple[int, bool]]:
        out: list[tuple[int, bool]] = []
        mirrors = (False, True) if self.allow_mirror_z else (False,)
        for rot in self.allowed_rotations:
            for mz in mirrors:
                out.append((rot, mz))
        return out

    def oriented(self, rot_cw: int = 0, mirror_z: bool = False) -> OrientedCell:
        """Return a cached transformed cell with minimum corner shifted to ``(0, 0, 0)``."""
        rot_cw = rot_cw % 4
        key = (rot_cw, mirror_z)
        if key in self._orient_cache:
            return self._orient_cache[key]

        raw_blocks: dict[Vec3, Block] = {}
        raw_nets: dict[Vec3, str] = {}
        for pos, blk in self.module._blocks.items():
            tpos = pos.transform(rot_cw=rot_cw, mirror_z=mirror_z)
            tblk = blk.transformed(rot_cw=rot_cw, mirror_z=mirror_z)
            raw_blocks[tpos] = tblk
            net = self.module._nets.get(pos)
            if net is not None:
                raw_nets[tpos] = net

        min_x = min(v.x for v in raw_blocks)
        min_y = min(v.y for v in raw_blocks)
        min_z = min(v.z for v in raw_blocks)
        max_x = max(v.x for v in raw_blocks)
        max_y = max(v.y for v in raw_blocks)
        max_z = max(v.z for v in raw_blocks)
        shift = Vec3(-min_x, -min_y, -min_z)

        blocks = {v.add(shift): b for v, b in raw_blocks.items()}
        nets = {v.add(shift): n for v, n in raw_nets.items()}
        pins: dict[str, CellPin] = {}
        for pname, pin in self.pins.items():
            tpos = pin.pos.transform(rot_cw=rot_cw, mirror_z=mirror_z).add(shift)
            tsdir = (pin.signal_dir.mirror_z() if mirror_z else pin.signal_dir).rotate_cw(rot_cw)
            pins[pname] = CellPin(
                name=pname,
                pos=tpos,
                direction=pin.direction,
                signal_dir=tsdir,
                net_name=pin.net_name,
                min_power=pin.min_power,
            )

        oc = OrientedCell(
            cell=self,
            rot_cw=rot_cw,
            mirror_z=mirror_z,
            size=Vec3(max_x - min_x + 1, max_y - min_y + 1, max_z - min_z + 1),
            origin_shift=shift,
            pins=pins,
            blocks=blocks,
            nets=nets,
            allowed_couplings=frozenset(self.module._allowed_net_pairs),
        )
        self._orient_cache[key] = oc
        return oc


class StdCellLibrary:
    """Registry of verified 3D Redstone standard cells."""

    def __init__(self, name: str = "default") -> None:
        self.name = name
        self._cells: dict[str, StdCell] = {}

    def register(self, cell: StdCell) -> StdCell:
        if cell.name in self._cells:
            raise ValueError(f"Duplicate standard cell {cell.name!r}")
        self._cells[cell.name] = cell
        return cell

    def get(self, name: str) -> StdCell:
        if name not in self._cells:
            raise KeyError(f"Unknown standard cell {name!r}")
        return self._cells[name]

    def __contains__(self, name: str) -> bool:
        return name in self._cells

    def names(self) -> list[str]:
        return sorted(self._cells)

    def verify_all(self, *, max_gt: int = 200) -> None:
        """Exhaustively verify placement, crosstalk, glass hygiene, and truth tables."""
        for cell in self._cells.values():
            world = cell.module.to_world(validate=True, verify_crosstalk=True)
            for pos, blk in world.iter_blocks():
                if blk.kind is BlockType.GLASS:
                    above = world.get_block(pos.up())
                    needs_floor = above.kind in (
                        BlockType.DUST,
                        BlockType.REPEATER,
                        BlockType.COMPARATOR,
                    ) or (above.kind is BlockType.TORCH and above.attached is Direction.DOWN)
                    if not needs_floor:
                        raise AssertionError(
                            f"Redundant GLASS at {pos} in standard cell {cell.name!r} "
                            f"(above={above.kind.value})"
                        )
            if cell.logic_fn is None:
                continue
            in_pins = sorted(p.name for p in cell.pins.values() if p.is_input)
            vectors = []
            for mask in range(1 << len(in_pins)):
                inp = {pname: (mask >> i) & 1 for i, pname in enumerate(in_pins)}
                exp = {k: int(bool(v)) for k, v in cell.logic_fn(inp).items()}
                vectors.append((inp, exp))
            tb = CircuitHarness.for_module(cell.module, verify_crosstalk=True)
            tb.verify_vectors(vectors, max_gt=max_gt)
