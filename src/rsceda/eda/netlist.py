"""Structural logic netlist intermediate representation for 3D Redstone synthesis."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rsceda.eda.stdcell import StdCellLibrary


@dataclass(frozen=True)
class PinRef:
    """Reference to either a primary I/O bit or an instance pin."""

    kind: str  # "PI", "PO", or "CELL"
    owner: str  # port name (for PI/PO) or instance name (for CELL)
    pin: str | int  # bit index (for PI/PO) or pin name (for CELL)

    def __str__(self) -> str:
        if self.kind == "PI":
            return f"in:{self.owner}[{self.pin}]"
        if self.kind == "PO":
            return f"out:{self.owner}[{self.pin}]"
        return f"{self.owner}.{self.pin}"


@dataclass
class Net:
    """Single-bit logical signal connecting one driver to one or more sinks."""

    name: str
    driver: PinRef | None = None
    sinks: list[PinRef] = field(default_factory=list)


@dataclass
class CellInstance:
    """Instantiation of a standard cell inside a ``Netlist``."""

    name: str
    cell_type: str
    pin_nets: dict[str, str] = field(default_factory=dict)
    group: str | None = None
    slice_idx: int | None = None


class Netlist:
    """Pure structural logic netlist independent of 3D physical coordinates."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.inputs: dict[str, int] = {}
        self.outputs: dict[str, int] = {}
        self.input_nets: dict[tuple[str, int], str] = {}
        self.output_nets: dict[tuple[str, int], str] = {}
        self.nets: dict[str, Net] = {}
        self.instances: dict[str, CellInstance] = {}
        self._auto_counter = 0

    def _fresh_name(self, prefix: str) -> str:
        self._auto_counter += 1
        return f"{prefix}_{self._auto_counter}"

    def _ensure_net(self, net_name: str) -> Net:
        if net_name not in self.nets:
            self.nets[net_name] = Net(name=net_name)
        return self.nets[net_name]

    def add_input(self, name: str, width: int = 1) -> list[str]:
        """Declare a primary input port/bus and return its per-bit net names."""
        if width < 1:
            raise ValueError("Input width must be at least 1")
        if name in self.inputs:
            raise ValueError(f"Duplicate input port {name!r}")
        self.inputs[name] = width
        result: list[str] = []
        for bit in range(width):
            net_name = name if width == 1 else f"{name}_{bit}"
            net = self._ensure_net(net_name)
            if net.driver is not None:
                raise ValueError(f"Net {net_name!r} already has driver {net.driver}")
            net.driver = PinRef("PI", name, bit)
            self.input_nets[(name, bit)] = net_name
            result.append(net_name)
        return result

    def add_output(self, name: str, nets: str | list[str]) -> None:
        """Bind a primary output port/bus to existing net name(s)."""
        net_list = [nets] if isinstance(nets, str) else list(nets)
        if not net_list:
            raise ValueError("Output width must be at least 1")
        if name in self.outputs:
            raise ValueError(f"Duplicate output port {name!r}")
        self.outputs[name] = len(net_list)
        for bit, net_name in enumerate(net_list):
            net = self._ensure_net(net_name)
            net.sinks.append(PinRef("PO", name, bit))
            self.output_nets[(name, bit)] = net_name

    def add_cell(
        self,
        cell_type: str,
        *,
        inputs: dict[str, str],
        outputs: list[str] | tuple[str, ...] = ("out",),
        name: str | None = None,
        group: str | None = None,
        slice_idx: int | None = None,
    ) -> dict[str, str]:
        """Instantiate a standard cell and connect its input and output nets.

        Returns a mapping ``{output_pin_name: created_net_name}``.
        """
        inst_name = name or self._fresh_name(cell_type.lower())
        if inst_name in self.instances:
            raise ValueError(f"Duplicate cell instance {inst_name!r}")

        pin_nets: dict[str, str] = {}
        for pin_name, net_name in inputs.items():
            net = self._ensure_net(net_name)
            net.sinks.append(PinRef("CELL", inst_name, pin_name))
            pin_nets[pin_name] = net_name

        out_map: dict[str, str] = {}
        for pin_name in outputs:
            net_name = f"{inst_name}_{pin_name}"
            net = self._ensure_net(net_name)
            if net.driver is not None:
                raise ValueError(f"Net {net_name!r} already has driver {net.driver}")
            net.driver = PinRef("CELL", inst_name, pin_name)
            pin_nets[pin_name] = net_name
            out_map[pin_name] = net_name

        self.instances[inst_name] = CellInstance(
            name=inst_name,
            cell_type=cell_type,
            pin_nets=pin_nets,
            group=group,
            slice_idx=slice_idx,
        )
        return out_map

    def gate(
        self,
        cell_type: str,
        *,
        name: str | None = None,
        group: str | None = None,
        slice_idx: int | None = None,
        **inputs: str,
    ) -> str:
        """Convenience helper for single-output standard cells (output pin ``out``)."""
        return self.add_cell(
            cell_type,
            inputs=inputs,
            outputs=("out",),
            name=name,
            group=group,
            slice_idx=slice_idx,
        )["out"]

    def validate(self, lib: StdCellLibrary | None = None) -> None:
        """Verify that every net has a driver and every instance matches ``lib``."""
        for net_name, net in self.nets.items():
            if net.driver is None:
                raise ValueError(f"Net {net_name!r} has no driver")
        if lib is not None:
            for inst in self.instances.values():
                cell = lib.get(inst.cell_type)
                expected_pins = set(cell.pins)
                got_pins = set(inst.pin_nets)
                if got_pins != expected_pins:
                    raise ValueError(
                        f"Instance {inst.name!r} ({inst.cell_type}) pins {sorted(got_pins)} "
                        f"do not match cell pins {sorted(expected_pins)}"
                    )

    def topological_levels(self, lib: StdCellLibrary) -> dict[str, int]:
        """Return topological depth (0 = driven directly by primary inputs) per instance."""
        indeg: dict[str, int] = {name: 0 for name in self.instances}
        adj: dict[str, list[str]] = {name: [] for name in self.instances}

        for inst in self.instances.values():
            cell = lib.get(inst.cell_type)
            for pin_name, net_name in inst.pin_nets.items():
                if cell.pins[pin_name].is_input:
                    drv = self.nets[net_name].driver
                    if drv is not None and drv.kind == "CELL":
                        adj[drv.owner].append(inst.name)
                        indeg[inst.name] += 1

        levels: dict[str, int] = {}
        q: deque[str] = deque(name for name, d in indeg.items() if d == 0)
        for name in q:
            levels[name] = 0

        while q:
            cur = q.popleft()
            cur_lv = levels[cur]
            for nxt in adj[cur]:
                levels[nxt] = max(levels.get(nxt, 0), cur_lv + 1)
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)

        # Assign any sequential cycle members cleanly to max_level + 1
        max_lv = max(levels.values(), default=0)
        for name in self.instances:
            if name not in levels:
                levels[name] = max_lv + 1
        return levels

    def evaluate(
        self,
        input_values: dict[str, int],
        lib: StdCellLibrary,
    ) -> dict[str, int]:
        """Evaluate a combinational netlist functionally for equivalence verification."""
        self.validate(lib)
        levels = self.topological_levels(lib)
        net_val: dict[str, int] = {}

        for port_name, width in self.inputs.items():
            val = input_values.get(port_name, 0)
            for bit in range(width):
                net_val[self.input_nets[(port_name, bit)]] = (val >> bit) & 1

        ordered = sorted(self.instances.values(), key=lambda inst: (levels[inst.name], inst.name))
        for inst in ordered:
            cell = lib.get(inst.cell_type)
            if cell.logic_fn is None:
                raise ValueError(f"Cell {cell.name!r} has no combinational logic_fn")
            in_map = {
                pin_name: net_val[inst.pin_nets[pin_name]]
                for pin_name, pin in cell.pins.items()
                if pin.is_input
            }
            out_map = cell.logic_fn(in_map)
            for pin_name, bit_val in out_map.items():
                net_val[inst.pin_nets[pin_name]] = int(bool(bit_val))

        result: dict[str, int] = {}
        for port_name, width in self.outputs.items():
            acc = 0
            for bit in range(width):
                if net_val[self.output_nets[(port_name, bit)]]:
                    acc |= 1 << bit
            result[port_name] = acc
        return result
