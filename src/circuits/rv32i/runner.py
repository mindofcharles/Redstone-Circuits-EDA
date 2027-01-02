"""High-level execution runner for the 3D Redstone RV32I processor."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from circuits.lib.tech import CircuitTech
from circuits.rv32i.hw.context import Rv32iLayoutInfo
from circuits.rv32i.hw.cpu import build_rv32i_cpu
from circuits.rv32i.sw.elf import ElfImage, load_elf32
from circuits.rv32i.sw.isa import Rv32iReferenceModel, Rv32iSnapshot
from rsceda.eda.config import MacroFlowConfig
from rsceda.hdl.harness import CircuitHarness


@dataclass(frozen=True)
class Rv32iRunResult:
    """Summary of running an RV32I program on the 3D Minecraft Redstone processor."""

    cycles: int
    total_game_ticks: int
    final_pc: int
    final_io_out: int
    halted: bool
    io_words: tuple[int, ...]
    uart_bytes: bytes


class Rv32iRunner:
    """Loads an ElfImage (or word arrays), builds the 3D Redstone RV32I CPU, and verifies cycle-by-cycle."""

    def __init__(
        self,
        image: ElfImage | Sequence[int],
        *,
        rodata_words: Sequence[int] = (),
        ram_words: int = 32,
        rom_words: int | None = None,
        density: str = "dense",
        tech: CircuitTech | None = None,
        flow: MacroFlowConfig | None = None,
        validate: bool = True,
        verify_crosstalk: bool = False,
    ) -> None:
        if isinstance(image, ElfImage):
            t_words = list(image.text_words)
            r_words = list(image.rodata_words)
        else:
            t_words = [w & 0xFFFFFFFF for w in image]
            r_words = [w & 0xFFFFFFFF for w in rodata_words]

        self.text_words = t_words
        self.rodata_words = r_words
        self.ram_words = ram_words
        self.module, self.layout = build_rv32i_cpu(
            t_words,
            rodata_words=r_words,
            ram_words=ram_words,
            rom_words=rom_words,
            density=density,
            tech=tech,
            flow=flow,
        )
        self.harness = CircuitHarness.for_module(
            self.module,
            validate=validate,
            verify_crosstalk=verify_crosstalk,
            settle=True,
        )
        self.ref = Rv32iReferenceModel(
            t_words,
            rodata_words=r_words,
            ram_words=ram_words,
            rom_words=self.layout.rom_words,
            drom_words=self.layout.drom_words if self.layout.has_rodata else None,
        )
        self.cycles = 0
        self.io_words: list[int] = []
        self.uart_bytes = bytearray()

        # Initialize clk=0, rst=0 and settle first instruction cleanly.
        self.harness.write("clk", 0)
        self.harness.write("rst", 0)
        self.harness.run_until_stable(max_gt=30_000)

    @classmethod
    def from_elf(
        cls,
        elf_path: str | Path,
        *,
        ram_words: int = 32,
        rom_words: int | None = None,
        density: str = "dense",
        tech: CircuitTech | None = None,
        flow: MacroFlowConfig | None = None,
        validate: bool = True,
        verify_crosstalk: bool = False,
    ) -> Rv32iRunner:
        """Create a runner directly from a compiled RV32I ELF32 binary."""
        return cls(
            load_elf32(elf_path),
            ram_words=ram_words,
            rom_words=rom_words,
            density=density,
            tech=tech,
            flow=flow,
            validate=validate,
            verify_crosstalk=verify_crosstalk,
        )

    @property
    def pc(self) -> int:
        return self.harness.read("pc")

    @property
    def io_out(self) -> int:
        return self.harness.read("io_out")

    @property
    def io_we(self) -> bool:
        return bool(self.harness.read("io_we"))

    @property
    def halted(self) -> bool:
        return bool(self.harness.read("halted"))

    def reset(self, *, max_gt: int = 30_000) -> tuple[int, int, bool]:
        """Pulse synchronous reset for one clock cycle."""
        self.harness.write("rst", 1)
        self.harness.run_until_stable(max_gt=max_gt)
        self.harness.write("clk", 1)
        self.harness.run_until_stable(max_gt=max_gt)
        self.harness.write("clk", 0)
        self.harness.write("rst", 0)
        self.harness.run_until_stable(max_gt=max_gt)
        self.ref.reset()
        self.cycles += 1
        return self.pc, self.io_out, self.halted

    def step_cycle(
        self,
        *,
        verify_against_ref: bool = True,
        max_gt: int = 30_000,
    ) -> tuple[int, int, bool, bool]:
        """Execute one clock cycle and return ``(pc, io_out, io_we_committed, halted)``."""
        io_write_now = self.io_we

        self.harness.write("clk", 1)
        self.harness.run_until_stable(max_gt=max_gt)
        self.harness.write("clk", 0)
        self.harness.run_until_stable(max_gt=max_gt)

        snap: Rv32iSnapshot = self.ref.step()
        self.cycles += 1
        hw_pc = self.pc
        hw_out = self.io_out
        hw_halt = self.halted

        if io_write_now:
            self.io_words.append(hw_out)
            self.uart_bytes.append(hw_out & 0xFF)

        if verify_against_ref:
            hw_state = (hw_pc, hw_out, io_write_now, hw_halt)
            ref_state = (snap.pc, snap.io_out, snap.io_we, snap.halted)
            if hw_state != ref_state:
                raise AssertionError(
                    f"RV32I mismatch after cycle {self.cycles}: "
                    f"hardware=(pc=0x{hw_pc:08X}, io_out=0x{hw_out:08X}, io_we={io_write_now}, halted={hw_halt}) "
                    f"vs golden=(pc=0x{snap.pc:08X}, io_out=0x{snap.io_out:08X}, io_we={snap.io_we}, halted={snap.halted})"
                )
        return hw_pc, hw_out, io_write_now, hw_halt

    def run_until_halt(
        self,
        *,
        max_cycles: int = 600,
        verify_against_ref: bool = True,
        max_gt: int = 30_000,
    ) -> Rv32iRunResult:
        """Step clock cycles until halted or max_cycles elapse."""
        for _ in range(max_cycles):
            if self.halted:
                break
            self.step_cycle(verify_against_ref=verify_against_ref, max_gt=max_gt)
        return Rv32iRunResult(
            cycles=self.cycles,
            total_game_ticks=self.harness.game_tick,
            final_pc=self.pc,
            final_io_out=self.io_out,
            halted=self.halted,
            io_words=tuple(self.io_words),
            uart_bytes=bytes(self.uart_bytes),
        )
