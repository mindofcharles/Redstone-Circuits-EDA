"""Mixed HDL top-level Design combining custom gate logic, library macros, and selectable flows."""

from __future__ import annotations

from typing import Sequence

from rsceda.eda.config import CellFlowConfig, MacroFlowConfig
from rsceda.eda.design_compile import compile_design
from rsceda.eda.design_types import (
    DesignCompileResult,
    MacroBusRef,
    MacroHandle,
    MacroPinRef,
    Signal,
    SignalBus,
    SinkLike,
    SourceLike,
    _DesignCell,
)
from rsceda.eda.macro_placer import MacroPlacementConstraint, MacroSpec
from rsceda.eda.stdcell import StdCellLibrary
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Direction


class Design:
    """Coordinate-free mixed HDL builder combining standard cells and hardware macros."""

    def __init__(self, name: str, *, stdcell_lib: StdCellLibrary | None = None) -> None:
        self.name = name
        self.stdcell_lib = stdcell_lib
        self._inputs: dict[str, tuple[int, tuple[str, ...]]] = {}
        self._outputs: dict[str, tuple[int, tuple[str, ...]]] = {}
        self._macros: dict[str, MacroSpec] = {}
        self._group_constraints: dict[str, MacroPlacementConstraint] = {}
        self._cells: dict[str, _DesignCell] = {}
        self._macro_sinks: dict[MacroPinRef, str] = {}
        self._macro_output_nets: dict[str, MacroPinRef] = {}
        self._auto_counter = 0

    def _fresh_name(self, prefix: str) -> str:
        self._auto_counter += 1
        return f"{prefix}_{self._auto_counter}"

    def add_input(self, name: str, width: int = 1) -> Signal | SignalBus:
        """Declare a primary input port (``width == 1``) or bus (``width > 1``)."""
        if width < 1:
            raise ValueError("width must be >= 1")
        if name in self._inputs or name in self._outputs:
            raise ValueError(f"Duplicate top-level port/bus name {name!r}")
        if width == 1:
            net = f"in:{name}"
            self._inputs[name] = (1, (net,))
            return Signal(net)
        nets = tuple(f"in:{name}[{i}]" for i in range(width))
        self._inputs[name] = (width, nets)
        return SignalBus(name, tuple(Signal(n) for n in nets))

    def const(self, value: int, width: int = 1) -> Signal | SignalBus:
        """Return a constant logic ``0``/``1`` signal or ``width``-bit constant bus."""
        if width < 1:
            raise ValueError("width must be >= 1")
        if width == 1:
            return Signal("const:1" if (value & 1) else "const:0")
        bits = tuple(
            Signal("const:1" if ((value >> i) & 1) else "const:0")
            for i in range(width)
        )
        return SignalBus(f"const_{value}", bits)

    def add_macro(
        self,
        name: str,
        module: Module,
        *,
        at: tuple[int, int, int] | None = None,
        rot_cw: int = 0,
        mirror_x: bool = False,
        mirror_z: bool = False,
        abut_to: str | None = None,
        abut_face: Direction | None = None,
        abut_gap: int = 4,
    ) -> MacroHandle:
        """Instantiate an existing ``Module`` macro with optional placement hints."""
        if name in self._macros:
            raise ValueError(f"Duplicate macro name {name!r}")
        constraint = MacroPlacementConstraint(
            at=at,
            rot_cw=rot_cw,
            mirror_x=mirror_x,
            mirror_z=mirror_z,
            abut_to=abut_to,
            abut_face=abut_face,
            abut_gap=abut_gap,
        )
        self._macros[name] = MacroSpec(name=name, module=module.clone(), constraint=constraint)
        return MacroHandle(name=name, module=self._macros[name].module)

    def constrain_group(
        self,
        group: str,
        *,
        at: tuple[int, int, int] | None = None,
        rot_cw: int = 0,
        mirror_x: bool = False,
        mirror_z: bool = False,
        abut_to: str | None = None,
        abut_face: Direction | None = None,
        abut_gap: int = 4,
    ) -> None:
        """Attach an optional placement constraint to an explicit cell ``group``."""
        self._group_constraints[group] = MacroPlacementConstraint(
            at=at,
            rot_cw=rot_cw,
            mirror_x=mirror_x,
            mirror_z=mirror_z,
            abut_to=abut_to,
            abut_face=abut_face,
            abut_gap=abut_gap,
        )

    def _resolve_source_nets(self, src: SourceLike) -> tuple[str, ...]:
        if isinstance(src, Signal):
            return (src.net,)
        if isinstance(src, SignalBus):
            return tuple(b.net for b in src.bits)
        if isinstance(src, MacroPinRef):
            if src.direction is PortDirection.INPUT:
                raise ValueError(f"Cannot read from macro INPUT pin {src.net_key!r}")
            self._macro_output_nets[src.net_key] = src
            return (src.net_key,)
        if isinstance(src, MacroBusRef):
            if src.direction is PortDirection.INPUT:
                raise ValueError(
                    f"Cannot read from macro INPUT bus {src.macro_name}.{src.bus_name}"
                )
            out: list[str] = []
            for bit_ref in src:
                self._macro_output_nets[bit_ref.net_key] = bit_ref
                out.append(bit_ref.net_key)
            return tuple(out)
        nets: list[str] = []
        for item in src:
            nets.extend(self._resolve_source_nets(item))
        return tuple(nets)

    def _resolve_sink_refs(self, dst: SinkLike) -> tuple[MacroPinRef, ...]:
        if isinstance(dst, MacroPinRef):
            if dst.direction is PortDirection.OUTPUT:
                raise ValueError(f"Cannot drive macro OUTPUT pin {dst.net_key!r}")
            return (dst,)
        if isinstance(dst, MacroBusRef):
            if dst.direction is PortDirection.OUTPUT:
                raise ValueError(
                    f"Cannot drive macro OUTPUT bus {dst.macro_name}.{dst.bus_name}"
                )
            return tuple(dst)
        refs: list[MacroPinRef] = []
        for item in dst:
            refs.extend(self._resolve_sink_refs(item))
        return tuple(refs)

    def add_cell(
        self,
        cell_type: str,
        *,
        inputs: dict[str, Signal | MacroPinRef],
        outputs: Sequence[str] = ("out",),
        name: str | None = None,
        group: str | None = None,
    ) -> dict[str, Signal]:
        """Instantiate a standard cell inside this ``Design``."""
        cname = name or self._fresh_name(cell_type.lower())
        if cname in self._cells:
            raise ValueError(f"Duplicate cell instance {cname!r}")
        in_nets: dict[str, str] = {}
        for pname, src in inputs.items():
            resolved = self._resolve_source_nets(src)
            if len(resolved) != 1:
                raise ValueError(
                    f"Cell input {cname}.{pname} requires 1-bit source, got {len(resolved)}"
                )
            in_nets[pname] = resolved[0]
        out_nets: dict[str, str] = {}
        out_signals: dict[str, Signal] = {}
        for pname in outputs:
            net = f"c:{cname}.{pname}"
            out_nets[pname] = net
            out_signals[pname] = Signal(net)
        self._cells[cname] = _DesignCell(
            name=cname,
            cell_type=cell_type,
            inputs=in_nets,
            outputs=out_nets,
            group=group,
        )
        return out_signals

    def gate(
        self,
        cell_type: str,
        *,
        name: str | None = None,
        group: str | None = None,
        **inputs: Signal | MacroPinRef,
    ) -> Signal:
        """Instantiate a single-output standard cell and return its output ``Signal``."""
        return self.add_cell(
            cell_type,
            inputs=inputs,
            outputs=("out",),
            name=name,
            group=group,
        )["out"]

    def connect(self, src: SourceLike, dst: SinkLike) -> None:
        """Connect a signal, bus, or macro output to a macro input port or bus."""
        src_nets = self._resolve_source_nets(src)
        dst_refs = self._resolve_sink_refs(dst)
        if len(src_nets) != len(dst_refs):
            raise ValueError(
                f"Width mismatch in Design.connect: source has {len(src_nets)} bit(s), "
                f"destination has {len(dst_refs)} bit(s)"
            )
        for net, ref in zip(src_nets, dst_refs):
            if ref in self._macro_sinks and self._macro_sinks[ref] != net:
                raise ValueError(
                    f"Macro input {ref.net_key!r} already driven by {self._macro_sinks[ref]!r}"
                )
            self._macro_sinks[ref] = net

    def add_output(self, name: str, src: SourceLike) -> None:
        """Expose a signal, bus, or macro output as a top-level primary output."""
        if name in self._inputs or name in self._outputs:
            raise ValueError(f"Duplicate top-level port/bus name {name!r}")
        nets = self._resolve_source_nets(src)
        if not nets:
            raise ValueError(f"Output {name!r} must have width >= 1")
        self._outputs[name] = (len(nets), nets)

    def compile(
        self,
        *,
        flow: MacroFlowConfig | None = None,
        cell_flow: CellFlowConfig | None = None,
        stdcell_lib: StdCellLibrary | None = None,
    ) -> DesignCompileResult:
        """Synthesize cell clusters, place macros, route 3D interconnect, and verify."""
        return compile_design(
            self,
            flow=flow,
            cell_flow=cell_flow,
            stdcell_lib=stdcell_lib,
        )


__all__ = [
    "Design",
    "DesignCompileResult",
    "MacroBusRef",
    "MacroHandle",
    "MacroPinRef",
    "Signal",
    "SignalBus",
]
