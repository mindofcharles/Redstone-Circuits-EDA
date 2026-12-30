"""High-level execution runner and autonomous clock wrapper for RedCore-8."""

from __future__ import annotations

from dataclasses import dataclass

from circuits.lib.clock import build_clock_generator
from circuits.lib.layout import LayoutConfig
from circuits.lib.tech import CircuitTech
from circuits.cpu8.sw.asm import assemble
from circuits.cpu8.hw.cpu import Cpu8LayoutInfo, build_cpu8
from circuits.cpu8.hw.v2 import build_cpu8_v2
from circuits.cpu8.hw.v3 import build_cpu8_v3
from circuits.cpu8.sw.isa import Cpu8ReferenceModel, Cpu8Snapshot
from rsceda.eda.config import MacroFlowConfig
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, Direction, Vec3


@dataclass(frozen=True)
class Cpu8RunResult:
    """Summary of running a RedCore-8 program on the 3D Redstone simulator."""

    cycles: int
    total_game_ticks: int
    final_pc: int
    final_io_out: int
    halted: bool
    io_outputs: tuple[int, ...]
    trace: tuple[tuple[int, int, bool], ...]


class Cpu8Runner:
    """Convenience driver that assembles, builds, simulates, and cross-checks RedCore-8."""

    def __init__(
        self,
        program: str | list[int] | tuple[int, ...],
        *,
        ram_words: int = 16,
        rom_words: int | None = None,
        layout: LayoutConfig | str | None = None,
        version: str = "v1",
        tech: CircuitTech | None = None,
        flow: MacroFlowConfig | None = None,
        verify_crosstalk: bool = False,
        validate: bool = True,
    ) -> None:
        self.words: list[int] = (
            assemble(program) if isinstance(program, str) else [w & 0xFFFF for w in program]
        )
        self.ram_words = ram_words
        self.rom_words = rom_words
        self.version = version
        if version == "v3":
            self.module, self.layout = build_cpu8_v3(
                self.words,
                ram_words=ram_words,
                rom_words=rom_words,
                tech=tech,
                flow=flow,
            )
        elif version == "v2":
            self.module, self.layout = build_cpu8_v2(
                self.words, ram_words=ram_words, rom_words=rom_words
            )
        elif version == "v1":
            self.module, self.layout = build_cpu8(
                self.words, ram_words=ram_words, rom_words=rom_words, layout=layout
            )
        else:
            raise ValueError(
                f"Unsupported cpu8 version: {version!r} (expected 'v1', 'v2', or 'v3')"
            )
        self.harness = CircuitHarness.for_module(
            self.module,
            validate=validate,
            verify_crosstalk=verify_crosstalk,
            settle=True,
        )
        self.ref = Cpu8ReferenceModel(
            self.words, ram_words=ram_words, rom_words=self.layout.rom_words
        )
        self.cycles = 0
        self.io_outputs: list[int] = []

        # Initialize inputs to clk=0, rst=0 and let instruction 0 settle cleanly.
        self.harness.write("clk", 0)
        self.harness.write("rst", 0)
        self.harness.run_until_stable(max_gt=5_000)

    @property
    def pc(self) -> int:
        return self.harness.read("pc")

    @property
    def io_out(self) -> int:
        return self.harness.read("io_out")

    @property
    def halted(self) -> bool:
        return bool(self.harness.read("halted"))

    def reset(self, *, max_gt: int = 5_000) -> tuple[int, int, bool]:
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
        max_gt: int = 5_000,
    ) -> tuple[int, int, bool]:
        """Execute one full clock cycle (rising edge commit, falling edge next fetch)."""
        prev_io_len = len(self.ref.io_history)
        self.harness.write("clk", 1)
        self.harness.run_until_stable(max_gt=max_gt)
        self.harness.write("clk", 0)
        self.harness.run_until_stable(max_gt=max_gt)

        snap: Cpu8Snapshot = self.ref.step()
        self.cycles += 1
        state = (self.pc, self.io_out, self.halted)

        if len(self.ref.io_history) > prev_io_len:
            self.io_outputs.append(state[1])

        if verify_against_ref:
            expected = (snap.pc, snap.io_out, snap.halted)
            if state != expected:
                raise AssertionError(
                    f"RedCore-8 mismatch after cycle {self.cycles}: "
                    f"hardware=(pc={state[0]}, io_out={state[1]}, halted={state[2]}) "
                    f"vs golden=(pc={expected[0]}, io_out={expected[1]}, halted={expected[2]})"
                )
        return state

    def run_until_halt(
        self,
        *,
        max_cycles: int = 200,
        verify_against_ref: bool = True,
        max_gt: int = 5_000,
    ) -> Cpu8RunResult:
        """Step clock cycles until HALT is asserted (or max_cycles elapse)."""
        trace: list[tuple[int, int, bool]] = []
        for _ in range(max_cycles):
            if self.halted:
                break
            trace.append(
                self.step_cycle(verify_against_ref=verify_against_ref, max_gt=max_gt)
            )
        return Cpu8RunResult(
            cycles=self.cycles,
            total_game_ticks=self.harness.game_tick,
            final_pc=self.pc,
            final_io_out=self.io_out,
            halted=self.halted,
            io_outputs=tuple(self.io_outputs),
            trace=tuple(trace),
        )


def build_clocked_cpu8(
    program: str | list[int] | tuple[int, ...],
    *,
    half_period_rt: int = 1500,
    ram_words: int = 16,
    rom_words: int | None = None,
    layout: LayoutConfig | str | None = None,
    version: str = "v1",
    tech: CircuitTech | None = None,
    flow: MacroFlowConfig | None = None,
) -> tuple[Module, Cpu8LayoutInfo]:
    """Wrap RedCore-8 with an internal ClockGenerator for autonomous self-clocked execution.

    Inputs: ``enable`` (starts/stops clock oscillation), ``rst`` (synchronous reset).
    Outputs: ``clk``, ``pc`` (8-bit), ``io_out`` (8-bit), ``halted``.
    """
    words = assemble(program) if isinstance(program, str) else [w & 0xFFFF for w in program]
    if version == "v3":
        cpu, info = build_cpu8_v3(
            words,
            ram_words=ram_words,
            rom_words=rom_words,
            tech=tech,
            flow=flow,
        )
    elif version == "v2":
        cpu, info = build_cpu8_v2(words, ram_words=ram_words, rom_words=rom_words)
    elif version == "v1":
        cpu, info = build_cpu8(words, ram_words=ram_words, rom_words=rom_words, layout=layout)
    else:
        raise ValueError(
            f"Unsupported cpu8 version: {version!r} (expected 'v1', 'v2', or 'v3')"
        )
    clk_gen = build_clock_generator(half_period_rt=half_period_rt)

    top = Module(f"clocked_{cpu.name}")
    cpu_inst = top.place(cpu, at=(0, 0, 0), name="cpu")
    cpu_clk = cpu_inst.port("clk")
    direction = cpu_clk.signal_dir
    assert direction is not None
    rotation = (Direction.EAST, Direction.SOUTH, Direction.WEST, Direction.NORTH).index(direction)
    spacing = 4
    tmp = Module("_tmp_clk")
    t_inst = tmp.place(clk_gen, rot_cw=rotation, name="cg")
    t_clk_out = t_inst.port_pos("clk")
    target = cpu_clk.pos.offset(direction.opposite, spacing)
    origin = Vec3(target.x - t_clk_out.x, target.y - t_clk_out.y, target.z - t_clk_out.z)
    cg_inst = top.place(clk_gen, at=origin, rot_cw=rotation, name="clk_gen")
    cg_out = cg_inst.port_pos("clk")

    route_straight(
        top,
        cg_out.offset(direction),
        direction,
        spacing - 2,
        repeater_interval=10,
        net="clk_link",
    )
    for pos in (cg_out, cpu_clk.pos):
        net = top._nets.get(pos)
        if net is not None:
            top.allow_net_coupling("clk_link", net)

    enable = cg_inst.port("enable")
    rst = cpu_inst.port("rst")
    top.add_port("enable", enable.pos, PortDirection.INPUT, signal_dir=enable.signal_dir)
    top.add_port("rst", rst.pos, PortDirection.INPUT, signal_dir=rst.signal_dir)
    top.add_port("clk", cg_out, PortDirection.OUTPUT, signal_dir=direction)
    top.add_bus("pc", cpu_inst.bus_positions("pc"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    top.add_bus("io_out", cpu_inst.bus_positions("io_out"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    top.add_port("halted", cpu_inst.port_pos("halted"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return top, info
