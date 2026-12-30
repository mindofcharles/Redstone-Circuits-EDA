"""Signal, bus, and macro-terminal handle types for the mixed HDL ``Design`` IR."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Sequence, overload

from rsceda.eda.compiler import CompileResult
from rsceda.eda.macro_flow import MacroFlowResult
from rsceda.eda.macro_placer import MacroPlacementResult
from rsceda.hdl.abutment import DensityReport
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Vec3


@dataclass(frozen=True)
class Signal:
    """Single-bit logical net inside a ``Design``."""

    net: str

    def __len__(self) -> int:
        return 1

    def __iter__(self) -> Iterator[Signal]:
        yield self

    def __getitem__(self, index: int) -> Signal:
        if index != 0:
            raise IndexError(f"Signal index out of range: {index}")
        return self


@dataclass(frozen=True)
class SignalBus:
    """LSB-first multi-bit logical bus inside a ``Design``."""

    name: str
    bits: tuple[Signal, ...]

    @property
    def width(self) -> int:
        return len(self.bits)

    def __len__(self) -> int:
        return len(self.bits)

    def __iter__(self) -> Iterator[Signal]:
        return iter(self.bits)

    @overload
    def __getitem__(self, index: int) -> Signal: ...

    @overload
    def __getitem__(self, index: slice) -> SignalBus: ...

    def __getitem__(self, index: int | slice) -> Signal | SignalBus:
        if isinstance(index, slice):
            return SignalBus(f"{self.name}_slice", self.bits[index])
        return self.bits[index]


@dataclass(frozen=True)
class MacroPinRef:
    """Reference to a single scalar port or one bit of a bus on a placed macro."""

    macro_name: str
    terminal_name: str
    bit_index: int | None
    direction: PortDirection

    @property
    def net_key(self) -> str:
        if self.bit_index is None:
            return f"m:{self.macro_name}.{self.terminal_name}"
        return f"m:{self.macro_name}.{self.terminal_name}[{self.bit_index}]"

    def __len__(self) -> int:
        return 1

    def __iter__(self) -> Iterator[MacroPinRef]:
        yield self


@dataclass(frozen=True)
class MacroBusRef:
    """Reference to a multi-bit bus (or slice) on a macro instance."""

    macro_name: str
    bus_name: str
    indices: tuple[int, ...]
    direction: PortDirection

    @property
    def width(self) -> int:
        return len(self.indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __iter__(self) -> Iterator[MacroPinRef]:
        for idx in self.indices:
            yield MacroPinRef(self.macro_name, self.bus_name, idx, self.direction)

    @overload
    def __getitem__(self, index: int) -> MacroPinRef: ...

    @overload
    def __getitem__(self, index: slice) -> MacroBusRef: ...

    def __getitem__(self, index: int | slice) -> MacroPinRef | MacroBusRef:
        if isinstance(index, slice):
            return MacroBusRef(
                self.macro_name, self.bus_name, self.indices[index], self.direction
            )
        return MacroPinRef(self.macro_name, self.bus_name, self.indices[index], self.direction)


@dataclass(frozen=True)
class MacroHandle:
    """Handle to a macro registered in a ``Design`` for querying ports and buses."""

    name: str
    module: Module

    def port(self, port_name: str) -> MacroPinRef:
        if port_name not in self.module.ports:
            raise KeyError(f"Macro {self.name!r} has no scalar port {port_name!r}")
        return MacroPinRef(self.name, port_name, None, self.module.ports[port_name].direction)

    def bus(self, bus_name: str) -> MacroBusRef:
        if bus_name not in self.module.buses:
            raise KeyError(f"Macro {self.name!r} has no bus {bus_name!r}")
        b = self.module.buses[bus_name]
        return MacroBusRef(self.name, bus_name, tuple(range(b.width)), b.direction)


@dataclass(frozen=True)
class _DesignCell:
    name: str
    cell_type: str
    inputs: dict[str, str]
    outputs: dict[str, str]
    group: str | None


@dataclass(frozen=True)
class DesignCompileResult:
    """Compiled 3D Redstone output of ``Design.compile``."""

    module: Module
    flow: MacroFlowResult
    placement: MacroPlacementResult
    synthesized_cells: dict[str, CompileResult] = field(default_factory=dict)
    density: DensityReport = field(
        default_factory=lambda: DensityReport(
            Vec3(0, 0, 0), Vec3(0, 0, 0), Vec3(0, 0, 0), 0, 0, 0, 0.0
        )
    )


SourceLike = Signal | SignalBus | MacroPinRef | MacroBusRef | Sequence[Signal | MacroPinRef]
SinkLike = MacroPinRef | MacroBusRef | Sequence[MacroPinRef]

__all__ = [
    "DesignCompileResult",
    "MacroBusRef",
    "MacroHandle",
    "MacroPinRef",
    "Signal",
    "SignalBus",
    "SinkLike",
    "SourceLike",
    "_DesignCell",
]
