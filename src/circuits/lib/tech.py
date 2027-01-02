"""Technology families and per-component override factories for standard Redstone IP."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Mapping, Sequence

from circuits.lib.arithmetic.dense_adder import build_dense_adder
from circuits.lib.arithmetic.dense_alu import build_dense_alu
from circuits.lib.arithmetic.folded_adder import build_folded_adder32
from circuits.lib.contracts import (
    AdderSpec,
    AluSpec,
    LatchSpec,
    ModuleContract,
    MuxSpec,
    RamSpec,
    RegFileSpec,
    RegisterSpec,
    RomSpec,
    assert_matches_contract,
)
from circuits.lib.mux.dense_mux import build_dense_mux
from circuits.lib.memory.dense_binary_latch import (
    build_dense_binary_latch,
    build_dense_binary_register,
)
from circuits.lib.memory.dense_binary_ram import build_dense_binary_ram
from circuits.lib.memory.dense_binary_ram_banked import build_dense_binary_ram_banked
from circuits.lib.memory.dense_binary_regfile import build_dense_binary_regfile
from circuits.lib.memory.dense_binary_rom import build_dense_binary_rom
from rsceda.hdl.module import Module

ComponentOverride = Callable[..., Module] | Module

_VALID_COMPONENTS = frozenset(
    ("latch", "register", "regfile", "ram", "rom", "adder", "alu", "mux")
)


def _pad_pow2_len(count: int) -> int:
    n = 2
    while n < count:
        n <<= 1
    return n


class CircuitTech:
    """Abstract technology family providing contract-checked standard hardware macros.

    Subclasses implement the ``_build_*`` hooks. Callers can swap any individual
    component via ``with_overrides(ram=..., alu=...)`` without editing upper-level
    processor builders.
    """

    verify_contracts: bool = True

    def _get_override(self, key: str) -> ComponentOverride | None:
        return None

    def with_overrides(self, **overrides: ComponentOverride) -> CircuitTech:
        """Return a new technology instance with selected component builders overridden."""
        raise NotImplementedError

    def _resolve(
        self,
        key: str,
        contract: ModuleContract,
        default_builder: Callable[[], Module],
        **override_kwargs: object,
    ) -> Module:
        override = self._get_override(key)
        if override is None:
            mod = default_builder()
        elif isinstance(override, Module):
            mod = override.clone()
        else:
            mod = override(**override_kwargs)
        if self.verify_contracts:
            assert_matches_contract(mod, contract)
        return mod

    def latch(self, width: int) -> Module:
        """Build a ``width``-bit level-sensitive latch."""
        return self._resolve(
            "latch",
            LatchSpec(width),
            lambda: self._build_latch(width),
            width=width,
        )

    def register(self, width: int, *, has_reset: bool = True) -> Module:
        """Build a ``width``-bit rising-edge synchronous register."""
        return self._resolve(
            "register",
            RegisterSpec(width, has_reset=has_reset),
            lambda: self._build_register(width, has_reset=has_reset),
            width=width,
            has_reset=has_reset,
        )

    def regfile(self, num_regs: int, width: int, *, zero_reg: bool = True) -> Module:
        """Build a 2R1W ``num_regs x width`` register file."""
        return self._resolve(
            "regfile",
            RegFileSpec(num_regs, width, read_ports=2),
            lambda: self._build_regfile(num_regs, width, zero_reg=zero_reg),
            num_regs=num_regs,
            width=width,
            zero_reg=zero_reg,
        )

    def ram(
        self,
        num_words: int,
        width: int,
        *,
        has_enable: bool = False,
        banks: int | None = None,
    ) -> Module:
        """Build a ``num_words x width`` synchronous-write RAM."""
        return self._resolve(
            "ram",
            RamSpec(num_words, width, has_enable=has_enable),
            lambda: self._build_ram(num_words, width, has_enable=has_enable, banks=banks),
            num_words=num_words,
            width=width,
            has_enable=has_enable,
            banks=banks,
        )

    def rom(
        self,
        words: Sequence[int],
        width: int,
        *,
        has_enable: bool = False,
        banks: int | None = None,
    ) -> Module:
        """Build a combinational ROM populated with ``words``."""
        if not words:
            raise ValueError("words cannot be empty")
        eff_words = _pad_pow2_len(len(words))
        return self._resolve(
            "rom",
            RomSpec(eff_words, width, has_enable=has_enable),
            lambda: self._build_rom(words, width, has_enable=has_enable, banks=banks),
            words=words,
            width=width,
            has_enable=has_enable,
            banks=banks,
        )

    def adder(self, width: int) -> Module:
        """Build a ``width``-bit binary adder."""
        return self._resolve(
            "adder",
            AdderSpec(width),
            lambda: self._build_adder(width),
            width=width,
        )

    def alu(self, width: int) -> Module:
        """Build a ``width``-bit multi-operation ALU."""
        return self._resolve(
            "alu",
            AluSpec(width),
            lambda: self._build_alu(width),
            width=width,
        )

    def mux(self, num_inputs: int, width: int) -> Module:
        """Build a ``num_inputs``:1 multiplexer of ``width`` bits."""
        return self._resolve(
            "mux",
            MuxSpec(num_inputs, width),
            lambda: self._build_mux(num_inputs, width),
            num_inputs=num_inputs,
            width=width,
        )

    def _build_latch(self, width: int) -> Module:
        raise NotImplementedError

    def _build_register(self, width: int, *, has_reset: bool) -> Module:
        raise NotImplementedError

    def _build_regfile(self, num_regs: int, width: int, *, zero_reg: bool) -> Module:
        raise NotImplementedError

    def _build_ram(
        self, num_words: int, width: int, *, has_enable: bool, banks: int | None
    ) -> Module:
        raise NotImplementedError

    def _build_rom(
        self, words: Sequence[int], width: int, *, has_enable: bool, banks: int | None
    ) -> Module:
        raise NotImplementedError

    def _build_adder(self, width: int) -> Module:
        raise NotImplementedError

    def _build_alu(self, width: int) -> Module:
        raise NotImplementedError

    def _build_mux(self, num_inputs: int, width: int) -> Module:
        raise NotImplementedError


@dataclass(frozen=True)
class DenseTech(CircuitTech):
    """Primary ultra-dense vertical-stack binary technology family.

    Automatically switches ``ram`` and ``rom`` into Z-tiled multi-bank arrays once
    word capacity exceeds ``ram_bank_words`` or ``rom_bank_words``.
    """

    ram_bank_words: int = 16
    rom_bank_words: int = 16
    verify_contracts: bool = True
    _overrides: tuple[tuple[str, ComponentOverride], ...] = field(default=(), repr=False)

    def _override_map(self) -> Mapping[str, ComponentOverride]:
        return dict(self._overrides)

    def _get_override(self, key: str) -> ComponentOverride | None:
        return self._override_map().get(key)

    def with_overrides(self, **overrides: ComponentOverride) -> DenseTech:
        """Return a new ``DenseTech`` with one or more component builders overridden."""
        unknown = sorted(set(overrides) - _VALID_COMPONENTS)
        if unknown:
            raise ValueError(
                f"Unknown component override(s): {unknown} "
                f"(valid: {sorted(_VALID_COMPONENTS)})"
            )
        merged = dict(self._overrides)
        merged.update(overrides)
        return replace(self, _overrides=tuple(sorted(merged.items())))

    def _build_latch(self, width: int) -> Module:
        return build_dense_binary_latch(width)

    def _build_register(self, width: int, *, has_reset: bool) -> Module:
        return build_dense_binary_register(width, has_reset=has_reset)

    def _build_regfile(self, num_regs: int, width: int, *, zero_reg: bool) -> Module:
        return build_dense_binary_regfile(num_regs, width, zero_reg=zero_reg)

    def _build_ram(
        self,
        num_words: int,
        width: int,
        *,
        has_enable: bool,
        banks: int | None,
    ) -> Module:
        if has_enable:
            return build_dense_binary_ram(num_words, width, has_enable=True)
        if banks is not None:
            return (
                build_dense_binary_ram(num_words, width)
                if banks == 1
                else build_dense_binary_ram_banked(num_words, width, banks=banks)
            )
        if num_words <= self.ram_bank_words:
            return build_dense_binary_ram(num_words, width)
        auto_banks = max(2, num_words // max(2, self.ram_bank_words))
        return build_dense_binary_ram_banked(num_words, width, banks=auto_banks)

    def _build_rom(
        self,
        words: Sequence[int],
        width: int,
        *,
        has_enable: bool,
        banks: int | None,
    ) -> Module:
        if has_enable:
            return build_dense_binary_rom(words, width, has_enable=True, banks=1)
        if banks is not None:
            return build_dense_binary_rom(words, width, banks=banks)
        eff_words = _pad_pow2_len(len(words))
        if eff_words <= self.rom_bank_words:
            eff_banks = 1
        elif eff_words <= self.rom_bank_words * 2:
            eff_banks = 2
        else:
            eff_banks = max(4, eff_words // max(2, self.rom_bank_words))
        return build_dense_binary_rom(words, width, banks=eff_banks)

    def _build_adder(self, width: int) -> Module:
        if width == 32:
            return build_folded_adder32()
        return build_dense_adder(width)

    def _build_alu(self, width: int) -> Module:
        return build_dense_alu(width)

    def _build_mux(self, num_inputs: int, width: int) -> Module:
        return build_dense_mux(num_inputs, width)


DEFAULT_TECH = DenseTech()

__all__ = [
    "CircuitTech",
    "ComponentOverride",
    "DEFAULT_TECH",
    "DenseTech",
]
