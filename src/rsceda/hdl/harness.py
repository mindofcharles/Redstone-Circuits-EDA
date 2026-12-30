"""Circuit verification harness, ASCII layer slicer, and waveform tracer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Protocol

from rsceda.hdl.module import Bus, Module, Port, PortDirection
from rsceda.sim.simulator import Simulator
from rsceda.sim.types import ALL_DIRECTIONS, Block, BlockType, ComparatorMode, Direction, Vec3, as_vec3
from rsceda.sim.world import World


def horizontal_lever_keepout(pin: Vec3, signal_dir: Direction) -> set[Vec3]:
    """Reserve the lever and adjacent blocks it or its floor/wall mount can power."""
    lever = pin.offset(signal_dir.opposite)
    anchors = (lever, lever.down(), lever.offset(signal_dir.opposite))
    return set(anchors) | {pos.offset(direction) for pos in anchors for direction in ALL_DIRECTIONS}


class SimulatorProtocol(Protocol):
    """Common runtime interface shared by Simulator and ReferenceSimulator."""

    world: World
    game_tick: int

    def set_lever(self, pos: Vec3 | tuple[int, int, int], powered: bool) -> None: ...
    def press_button(self, pos: Vec3 | tuple[int, int, int]) -> None: ...
    def step_gt(self, count: int = 1) -> None: ...
    def step_rt(self, count: int = 1) -> None: ...
    def run_until_stable(self, max_gt: int = 10_000) -> int: ...
    def get_signal_at(self, pos: Vec3 | tuple[int, int, int]) -> int: ...
    def get_dust_power(self, pos: Vec3 | tuple[int, int, int]) -> int: ...
    def get_torch_lit(self, pos: Vec3 | tuple[int, int, int]) -> bool: ...
    def get_repeater_powered(self, pos: Vec3 | tuple[int, int, int]) -> bool: ...
    def get_repeater_locked(self, pos: Vec3 | tuple[int, int, int]) -> bool: ...
    def get_comparator_output(self, pos: Vec3 | tuple[int, int, int]) -> int: ...
    def get_lamp_lit(self, pos: Vec3 | tuple[int, int, int]) -> bool: ...
    def get_lever_powered(self, pos: Vec3 | tuple[int, int, int]) -> bool: ...
    def get_button_powered(self, pos: Vec3 | tuple[int, int, int]) -> bool: ...


class CircuitHarness:
    """High-level named port and bus driver/observer for verifying Redstone circuits."""

    def __init__(
        self,
        module: Module,
        *,
        simulator: SimulatorProtocol | None = None,
        validate: bool = True,
        verify_crosstalk: bool = False,
        raise_on_burnout: bool = False,
        settle: bool = True,
        backend: str = "auto",
    ) -> None:
        self.module = module
        self.ports: dict[str, Port] = module.ports
        self.buses: dict[str, Bus] = module.buses

        if simulator is not None:
            self.sim: SimulatorProtocol = simulator
        else:
            world = module.to_world(
                validate=validate,
                verify_crosstalk=verify_crosstalk,
            )
            self.sim = Simulator(
                world,
                validate=False,
                raise_on_burnout=raise_on_burnout,
                backend=backend,
            )

        if settle:
            self.sim.run_until_stable()

    @classmethod
    def for_module(
        cls,
        module: Module,
        *,
        validate: bool = True,
        verify_crosstalk: bool = False,
        raise_on_burnout: bool = False,
        settle: bool = True,
        use_reference: bool = False,
        backend: str = "auto",
    ) -> CircuitHarness:
        """Wrap a pure hardware Module with temporary LEVER drivers on INPUT ports/buses.

        This allows any composable lever-free circuit module to be verified standalone
        without modifying the module itself.
        """
        from rsceda.sim.reference import ReferenceSimulator

        wrapper = Module(f"tb_{module.name}")
        inst = wrapper.place(module, at=(0, 0, 0), name="dut")

        def attach_driver(pin_pos: Vec3, signal_dir: Direction | None) -> Vec3:
            existing = wrapper.get_block(pin_pos)
            if existing.kind in (BlockType.LEVER, BlockType.BUTTON):
                return pin_pos
            if signal_dir is None:
                raise ValueError(
                    f"Input pin at {pin_pos} in module {module.name!r} has no signal_dir "
                    "for automatic lever attachment"
                )
            if signal_dir is Direction.DOWN:
                # Top-face input: LEVER(DOWN) at pin+1Y directly attached to SOLID at pin.
                lever_pos = pin_pos.up(1)
                if wrapper.get_block(pin_pos).kind is BlockType.AIR:
                    wrapper.set_block(pin_pos, Block.solid(), allow_shared_solid=True)
                wrapper.set_block(lever_pos, Block.lever(Direction.DOWN, powered=False))
                return lever_pos
            if signal_dir is Direction.UP:
                # Bottom-face input: ceiling LEVER(UP) at pin-1Y directly attached to SOLID at pin.
                lever_pos = pin_pos.down(1)
                if wrapper.get_block(pin_pos).kind is BlockType.AIR:
                    wrapper.set_block(pin_pos, Block.solid(), allow_shared_solid=True)
                wrapper.set_block(lever_pos, Block.lever(Direction.UP, powered=False))
                return lever_pos
            lever_pos = pin_pos.offset(signal_dir.opposite)
            # Prefer a wall lever mounted 2 blocks outward if the floor slot below lever_pos
            # would touch any active/conductive module block (prevents Y=2 vertical crosstalk).
            floor_pos = lever_pos.down()
            floor_busy = wrapper.get_block(floor_pos).kind is not BlockType.AIR
            if not floor_busy:
                for hd in (Direction.NORTH, Direction.EAST, Direction.SOUTH, Direction.WEST, Direction.DOWN):
                    nb = wrapper.get_block(floor_pos.offset(hd))
                    if nb.kind not in (BlockType.AIR, BlockType.GLASS):
                        floor_busy = True
                        break
            host_wall = pin_pos.offset(signal_dir.opposite, 2)
            if floor_busy and wrapper.get_block(host_wall).kind is BlockType.AIR:
                wrapper.set_block(host_wall, Block.solid(), allow_shared_solid=True)
                wrapper.set_block(
                    lever_pos,
                    Block.lever(signal_dir.opposite, powered=False),
                )
                return lever_pos
            if wrapper.get_block(floor_pos).kind is BlockType.AIR:
                wrapper.set_block(floor_pos, Block.solid(), allow_shared_solid=True)
            wrapper.set_block(
                lever_pos, Block.lever(Direction.DOWN, powered=False)
            )
            return lever_pos

        for name, port in inst.ports.items():
            if port.direction is PortDirection.INPUT:
                drv = attach_driver(port.pos, port.signal_dir)
                wrapper.add_port(name, drv, PortDirection.INPUT, signal_dir=port.signal_dir)
            else:
                wrapper.add_port(name, port.pos, port.direction, signal_dir=port.signal_dir)

        for name, bus in inst.buses.items():
            if bus.direction is PortDirection.INPUT:
                drvs = [
                    attach_driver(p, bus.bit_signal_dir(i))
                    for i, p in enumerate(bus.positions)
                ]
                wrapper.add_bus(
                    name,
                    drvs,
                    PortDirection.INPUT,
                    signal_dir=bus.signal_dir,
                    signal_dirs=bus.signal_dirs,
                )
            else:
                wrapper.add_bus(
                    name,
                    bus.positions,
                    bus.direction,
                    signal_dir=bus.signal_dir,
                    signal_dirs=bus.signal_dirs,
                )

        world = wrapper.to_world(
            validate=validate,
            verify_crosstalk=verify_crosstalk,
        )
        sim: SimulatorProtocol
        if use_reference:
            sim = ReferenceSimulator(
                world, validate=False, raise_on_burnout=raise_on_burnout
            )
        else:
            sim = Simulator(
                world,
                validate=False,
                raise_on_burnout=raise_on_burnout,
                backend=backend,
            )
        return cls(wrapper, simulator=sim, settle=settle)

    @property
    def game_tick(self) -> int:
        return self.sim.game_tick

    def write_bit(self, port_name: str, value: bool | int) -> None:
        """Drive a single-bit LEVER port."""
        port = self.ports[port_name]
        self.sim.set_lever(port.pos, bool(value))

    def pulse(self, port_name: str) -> None:
        """Trigger a BUTTON port."""
        port = self.ports[port_name]
        self.sim.press_button(port.pos)

    def write(self, name: str, value: int) -> None:
        """Write a binary value to a Port or an unsigned LSB-first integer to a Bus."""
        if name in self.ports:
            self.write_bit(name, bool(value))
            return
        if name in self.buses:
            bus = self.buses[name]
            if value < 0 or value >= (1 << bus.width):
                raise ValueError(
                    f"Value {value} out of range for {bus.width}-bit bus {name!r}"
                )
            for idx, pos in enumerate(bus.positions):
                self.sim.set_lever(pos, bool((value >> idx) & 1))
            return
        raise KeyError(f"Unknown port or bus {name!r}")

    def read_analog(self, port_name: str) -> int:
        """Read the raw 0..15 signal strength of a single Port."""
        port = self.ports[port_name]
        return self.sim.get_signal_at(port.pos)

    def read_bit(self, port_name: str) -> bool:
        """Read the boolean (nonzero) state of a single Port."""
        return self.read_analog(port_name) > 0

    def read(self, name: str) -> int:
        """Read 0/1 from a Port or an unsigned LSB-first integer from a Bus."""
        if name in self.ports:
            return 1 if self.read_bit(name) else 0
        if name in self.buses:
            bus = self.buses[name]
            result = 0
            for idx, pos in enumerate(bus.positions):
                if self.sim.get_signal_at(pos) > 0:
                    result |= 1 << idx
            return result
        raise KeyError(f"Unknown port or bus {name!r}")

    def step_gt(self, count: int = 1) -> None:
        self.sim.step_gt(count)

    def step_rt(self, count: int = 1) -> None:
        self.sim.step_rt(count)

    def run_until_stable(self, max_gt: int = 10_000) -> int:
        return self.sim.run_until_stable(max_gt=max_gt)

    def verify_vectors(
        self,
        vectors: Iterable[tuple[dict[str, int], dict[str, int]]],
        *,
        max_gt: int = 1_000,
    ) -> int:
        """Apply a sequence of (inputs, expected_outputs) test vectors and assert matches.

        Returns the maximum settling time in game ticks observed across all vectors.
        """
        worst_gt = 0
        for idx, (inputs, expected) in enumerate(vectors):
            for name, val in inputs.items():
                self.write(name, val)
            elapsed = self.run_until_stable(max_gt=max_gt)
            if elapsed > worst_gt:
                worst_gt = elapsed
            actual = {name: self.read(name) for name in expected}
            if actual != expected:
                raise AssertionError(
                    f"Vector #{idx} mismatch for inputs={inputs}: "
                    f"expected={expected}, actual={actual} (at gt={self.game_tick})"
                )
        return worst_gt


_DIR_ARROWS: dict[Direction, str] = {
    Direction.NORTH: "^",
    Direction.EAST: ">",
    Direction.SOUTH: "v",
    Direction.WEST: "<",
}


def _block_cell(sim: SimulatorProtocol, pos: Vec3, block: Block) -> str:
    kind = block.kind
    if kind is BlockType.AIR:
        return "  "
    if kind is BlockType.SOLID:
        return "%%" if sim.get_signal_at(pos) > 0 else "##"
    if kind is BlockType.TARGET:
        return "@@"
    if kind is BlockType.GLASS:
        return "GG"
    if kind is BlockType.DUST:
        power = sim.get_dust_power(pos)
        return ".." if power == 0 else f"+{power:X}"
    if kind is BlockType.TORCH:
        return "T*" if sim.get_torch_lit(pos) else "t."
    if kind is BlockType.REPEATER:
        assert block.facing is not None
        arrow = _DIR_ARROWS[block.facing]
        if sim.get_repeater_locked(pos):
            return f"={arrow}"
        return f"{arrow}{block.delay}" if sim.get_repeater_powered(pos) else f".{arrow}"
    if kind is BlockType.COMPARATOR:
        assert block.facing is not None
        arrow = _DIR_ARROWS[block.facing]
        prefix = "S" if block.mode is ComparatorMode.SUBTRACT else "C"
        return f"{prefix}{arrow}"
    if kind is BlockType.LEVER:
        return "V1" if sim.get_lever_powered(pos) else "V0"
    if kind is BlockType.BUTTON:
        return "B1" if sim.get_button_powered(pos) else "B0"
    if kind is BlockType.REDSTONE_BLOCK:
        return "RB"
    if kind is BlockType.SIGNAL_SOURCE:
        return f"Q{block.level:X}"
    if kind is BlockType.LAMP:
        return "L1" if sim.get_lamp_lit(pos) else "L0"
    return "??"


def render_layer_ascii(
    sim: SimulatorProtocol,
    y: int,
    *,
    x_range: tuple[int, int] | None = None,
    z_range: tuple[int, int] | None = None,
) -> str:
    """Render a horizontal Y-layer slice of the simulation as a two-character grid.

    North (-Z) is at the top and East (+X) is to the right.
    """
    bounds = sim.world.bounds()
    if bounds is None:
        return f"Layer y={y} (empty world)"
    min_b, max_b = bounds
    x0, x1 = x_range if x_range is not None else (min_b.x, max_b.x)
    z0, z1 = z_range if z_range is not None else (min_b.z, max_b.z)

    header = f"Layer y={y} (gt={sim.game_tick})  x=[{x0}..{x1}]  z=[{z0}..{z1}]"
    x_labels = "     " + " ".join(f"{x:>2}" for x in range(x0, x1 + 1))
    lines = [header, x_labels]
    for z in range(z0, z1 + 1):
        cells = [
            _block_cell(sim, Vec3(x, y, z), sim.world.get_block(Vec3(x, y, z)))
            for x in range(x0, x1 + 1)
        ]
        lines.append(f"{z:>4} " + " ".join(cells))
    return "\n".join(lines)


@dataclass
class _Probe:
    name: str
    reader: Callable[[], int]
    is_bus: bool
    width: int


class WaveformRecorder:
    """Records named signals over game ticks and renders an ASCII timing diagram."""

    def __init__(self, sim: SimulatorProtocol) -> None:
        self.sim = sim
        self._probes: list[_Probe] = []
        self.ticks: list[int] = []
        self.samples: dict[str, list[int]] = {}

    def add_pos(self, name: str, pos: Vec3 | tuple[int, int, int]) -> None:
        """Probe a single three-dimensional coordinate (0..15 signal)."""
        v = as_vec3(pos)
        self._probes.append(
            _Probe(name=name, reader=lambda: self.sim.get_signal_at(v), is_bus=False, width=1)
        )
        self.samples[name] = []

    def add_harness_port(self, harness: CircuitHarness, name: str) -> None:
        """Probe a named Port or Bus from a CircuitHarness."""
        if name in harness.buses:
            bus = harness.buses[name]
            self._probes.append(
                _Probe(
                    name=name,
                    reader=lambda: harness.read(name),
                    is_bus=True,
                    width=bus.width,
                )
            )
        else:
            self._probes.append(
                _Probe(
                    name=name,
                    reader=lambda: harness.read(name),
                    is_bus=False,
                    width=1,
                )
            )
        self.samples[name] = []

    def sample(self) -> None:
        """Capture one snapshot at the simulator's current game tick."""
        self.ticks.append(self.sim.game_tick)
        for probe in self._probes:
            self.samples[probe.name].append(probe.reader())

    def step_and_sample_gt(self, count: int = 1) -> None:
        """Advance count game ticks, sampling after each game tick."""
        for _ in range(count):
            self.sim.step_gt(1)
            self.sample()

    def render_ascii(self) -> str:
        """Format recorded samples as a compact ASCII timing table."""
        if not self.ticks:
            return "(no samples recorded)"
        name_w = max(len("gt"), *(len(p.name) for p in self._probes))
        lines = [
            f"{'gt':>{name_w}} | " + " ".join(f"{t:>2}" for t in self.ticks),
            "-" * (name_w + 3 + 3 * len(self.ticks)),
        ]
        for probe in self._probes:
            vals = self.samples[probe.name]
            if probe.is_bus:
                rendered = " ".join(f"{v:>2X}" for v in vals)
            else:
                rendered = " ".join(" 1" if v > 0 else " ." for v in vals)
            lines.append(f"{probe.name:>{name_w}} | {rendered}")
        return "\n".join(lines)
