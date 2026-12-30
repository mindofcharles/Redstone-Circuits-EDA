"""Standard port, bus, and timing contracts for composable Redstone circuit macros."""

from __future__ import annotations

from dataclasses import dataclass

from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Direction


class ContractError(ValueError):
    """Raised when a Module does not satisfy a required ``ModuleContract``."""

    def __init__(self, module_name: str, contract_kind: str, violations: list[str]) -> None:
        self.module_name = module_name
        self.contract_kind = contract_kind
        self.violations = list(violations)
        details = "; ".join(violations)
        super().__init__(
            f"Module {module_name!r} violates {contract_kind} contract: {details}"
        )


@dataclass(frozen=True)
class PortExpectation:
    """Required scalar port signature within a ``ModuleContract``."""

    name: str
    direction: PortDirection
    required_dir: Direction | None = None


@dataclass(frozen=True)
class BusExpectation:
    """Required multi-bit bus signature within a ``ModuleContract``."""

    name: str
    width: int
    direction: PortDirection
    required_dir: Direction | None = None


@dataclass(frozen=True)
class ModuleContract:
    """Structural interface and timing specification for a reusable hardware block."""

    kind: str
    ports: tuple[PortExpectation, ...] = ()
    buses: tuple[BusExpectation, ...] = ()
    timing: str = ""

    def check(self, module: Module) -> list[str]:
        """Return a list of contract violation descriptions (empty when compliant)."""
        violations: list[str] = []
        mod_ports = module.ports
        mod_buses = module.buses

        for exp in self.ports:
            port = mod_ports.get(exp.name)
            if port is None:
                violations.append(f"missing scalar port {exp.name!r}")
                continue
            if port.direction is not exp.direction:
                violations.append(
                    f"port {exp.name!r} direction={port.direction.value!r}, "
                    f"expected {exp.direction.value!r}"
                )
            if port.signal_dir is None:
                violations.append(f"port {exp.name!r} is missing signal_dir")
            elif exp.required_dir is not None and port.signal_dir is not exp.required_dir:
                violations.append(
                    f"port {exp.name!r} signal_dir={port.signal_dir.name}, "
                    f"expected {exp.required_dir.name}"
                )

        for exp in self.buses:
            bus = mod_buses.get(exp.name)
            if bus is None:
                violations.append(f"missing bus {exp.name!r}")
                continue
            if bus.direction is not exp.direction:
                violations.append(
                    f"bus {exp.name!r} direction={bus.direction.value!r}, "
                    f"expected {exp.direction.value!r}"
                )
            if bus.width != exp.width:
                violations.append(
                    f"bus {exp.name!r} width={bus.width}, expected {exp.width}"
                )
            for idx in range(bus.width):
                bdir = bus.bit_signal_dir(idx)
                if bdir is None:
                    violations.append(f"bus {exp.name!r}[{idx}] is missing signal_dir")
                    break
                if exp.required_dir is not None and bdir is not exp.required_dir:
                    violations.append(
                        f"bus {exp.name!r}[{idx}] signal_dir={bdir.name}, "
                        f"expected {exp.required_dir.name}"
                    )
                    break

        return violations

    def validate(self, module: Module) -> None:
        """Raise ``ContractError`` if ``module`` violates this contract."""
        violations = self.check(module)
        if violations:
            raise ContractError(module.name, self.kind, violations)


def _addr_bits(count: int, label: str) -> int:
    if count < 2 or (count & (count - 1)) != 0:
        raise ValueError(f"{label} must be a power of two >= 2, got {count}")
    return count.bit_length() - 1


def LatchSpec(width: int) -> ModuleContract:
    """Contract for a level-sensitive transparent latch (active-high ``lock``)."""
    if width < 1:
        raise ValueError("width must be at least 1")
    return ModuleContract(
        kind=f"Latch({width})",
        ports=(PortExpectation("lock", PortDirection.INPUT),),
        buses=(
            BusExpectation("d", width, PortDirection.INPUT),
            BusExpectation("q", width, PortDirection.OUTPUT),
        ),
        timing="transparent when lock == 0; holds value when lock == 1",
    )


def RegisterSpec(width: int, *, has_reset: bool = True) -> ModuleContract:
    """Contract for a rising-edge synchronous register with write enable and optional reset."""
    if width < 1:
        raise ValueError("width must be at least 1")
    ports = [
        PortExpectation("clk", PortDirection.INPUT),
        PortExpectation("we", PortDirection.INPUT),
    ]
    if has_reset:
        ports.append(PortExpectation("rst", PortDirection.INPUT))
    return ModuleContract(
        kind=f"Register({width}, has_reset={has_reset})",
        ports=tuple(ports),
        buses=(
            BusExpectation("d", width, PortDirection.INPUT),
            BusExpectation("q", width, PortDirection.OUTPUT),
        ),
        timing="rising-edge clk commit gated by we; synchronous active-high rst",
    )


def RegFileSpec(num_regs: int, width: int, *, read_ports: int = 2) -> ModuleContract:
    """Contract for a synchronous-write, combinational-read register file."""
    if width < 1:
        raise ValueError("width must be at least 1")
    if read_ports not in (1, 2):
        raise ValueError(f"read_ports must be 1 or 2, got {read_ports}")
    ab = _addr_bits(num_regs, "num_regs")
    buses = [
        BusExpectation("waddr", ab, PortDirection.INPUT),
        BusExpectation("wdata", width, PortDirection.INPUT),
    ]
    if read_ports == 2:
        buses.extend(
            (
                BusExpectation("raddr1", ab, PortDirection.INPUT),
                BusExpectation("raddr2", ab, PortDirection.INPUT),
                BusExpectation("rdata1", width, PortDirection.OUTPUT),
                BusExpectation("rdata2", width, PortDirection.OUTPUT),
            )
        )
    else:
        buses.extend(
            (
                BusExpectation("raddr", ab, PortDirection.INPUT),
                BusExpectation("rdata", width, PortDirection.OUTPUT),
            )
        )
    return ModuleContract(
        kind=f"RegFile({num_regs}x{width}, {read_ports}R1W)",
        ports=(
            PortExpectation("clk", PortDirection.INPUT),
            PortExpectation("we", PortDirection.INPUT),
        ),
        buses=tuple(buses),
        timing="rising-edge clk write gated by we; combinational read",
    )


def RamSpec(num_words: int, width: int, *, has_enable: bool = False) -> ModuleContract:
    """Contract for a single-port synchronous-write, combinational-read RAM."""
    if width < 1:
        raise ValueError("width must be at least 1")
    ab = _addr_bits(num_words, "num_words")
    ports = [
        PortExpectation("clk", PortDirection.INPUT),
        PortExpectation("we", PortDirection.INPUT),
    ]
    if has_enable:
        ports.append(PortExpectation("en", PortDirection.INPUT))
    return ModuleContract(
        kind=f"RAM({num_words}x{width}, has_enable={has_enable})",
        ports=tuple(ports),
        buses=(
            BusExpectation("addr", ab, PortDirection.INPUT),
            BusExpectation("wdata", width, PortDirection.INPUT),
            BusExpectation("rdata", width, PortDirection.OUTPUT),
        ),
        timing="rising-edge clk write gated by we; combinational read",
    )


def RomSpec(num_words: int, width: int, *, has_enable: bool = False) -> ModuleContract:
    """Contract for a combinational read-only memory."""
    if width < 1:
        raise ValueError("width must be at least 1")
    ab = _addr_bits(num_words, "num_words")
    ports = (PortExpectation("en", PortDirection.INPUT),) if has_enable else ()
    return ModuleContract(
        kind=f"ROM({num_words}x{width}, has_enable={has_enable})",
        ports=ports,
        buses=(
            BusExpectation("addr", ab, PortDirection.INPUT),
            BusExpectation("data", width, PortDirection.OUTPUT),
        ),
        timing="combinational lookup",
    )


def AdderSpec(width: int) -> ModuleContract:
    """Contract for a ripple/carry-chain binary adder with carry-in and carry-out."""
    if width < 1:
        raise ValueError("width must be at least 1")
    return ModuleContract(
        kind=f"Adder({width})",
        ports=(
            PortExpectation("cin", PortDirection.INPUT),
            PortExpectation("cout", PortDirection.OUTPUT),
        ),
        buses=(
            BusExpectation("a", width, PortDirection.INPUT),
            BusExpectation("b", width, PortDirection.INPUT),
            BusExpectation("sum", width, PortDirection.OUTPUT),
        ),
        timing="combinational",
    )


def AluSpec(width: int, *, op_bits: int = 4) -> ModuleContract:
    """Contract for a multi-operation ALU exposing ``result`` and ``zero`` flag."""
    if width < 1:
        raise ValueError("width must be at least 1")
    if op_bits < 1:
        raise ValueError("op_bits must be at least 1")
    return ModuleContract(
        kind=f"ALU({width}, op_bits={op_bits})",
        ports=(PortExpectation("zero", PortDirection.OUTPUT),),
        buses=(
            BusExpectation("a", width, PortDirection.INPUT),
            BusExpectation("b", width, PortDirection.INPUT),
            BusExpectation("op", op_bits, PortDirection.INPUT),
            BusExpectation("result", width, PortDirection.OUTPUT),
        ),
        timing="combinational",
    )


def MuxSpec(num_inputs: int, width: int) -> ModuleContract:
    """Contract for an N:1 multi-bit multiplexer aligned with ``dense_mux`` port names."""
    if num_inputs < 2:
        raise ValueError("num_inputs must be >= 2")
    if width < 1:
        raise ValueError("width must be at least 1")
    sel_bits = (num_inputs - 1).bit_length()
    letter_names = ("a", "b", "c", "d")
    in_names = letter_names[:num_inputs] if num_inputs <= 4 else tuple(
        f"in_{i}" for i in range(num_inputs)
    )
    ports = (PortExpectation("sel", PortDirection.INPUT),) if sel_bits == 1 else ()
    buses = []
    if sel_bits > 1:
        buses.append(BusExpectation("sel", sel_bits, PortDirection.INPUT))
    for name in in_names:
        buses.append(BusExpectation(name, width, PortDirection.INPUT))
    buses.append(BusExpectation("y", width, PortDirection.OUTPUT))
    return ModuleContract(
        kind=f"Mux({num_inputs}x{width})",
        ports=ports,
        buses=tuple(buses),
        timing="combinational",
    )


def assert_matches_contract(module: Module, contract: ModuleContract) -> None:
    """Validate ``module`` against ``contract``, raising ``ContractError`` on mismatch."""
    contract.validate(module)


__all__ = [
    "AdderSpec",
    "AluSpec",
    "BusExpectation",
    "ContractError",
    "LatchSpec",
    "ModuleContract",
    "MuxSpec",
    "PortExpectation",
    "RamSpec",
    "RegFileSpec",
    "RegisterSpec",
    "RomSpec",
    "assert_matches_contract",
]
