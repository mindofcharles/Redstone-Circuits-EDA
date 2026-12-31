"""Enable-controlled Redstone clock generator for sequential circuits."""

from __future__ import annotations

from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def build_clock_generator(half_period_rt: int = 6) -> Module:
    """Build an enable-controlled Redstone clock with configurable half-period.

    When ``enable == 0``, ``clk`` is held steadily LOW (0) and the oscillator stops.
    When ``enable == 1``, ``clk`` oscillates cleanly with period ``2 * half_period_rt``
    Redstone ticks (minimum ``half_period_rt = 4``).

    Input: ``enable`` at (0, 1, 0) (``signal_dir=EAST``).
    Output: ``clk`` at the East output terminal (``signal_dir=EAST``).
    """
    if half_period_rt < 4:
        raise ValueError("half_period_rt must be at least 4")

    # The comparator and its side repeater each take one redstone tick.
    remaining = half_period_rt - 2
    groups, tail = divmod(remaining, 4)
    delays = [4] * groups
    if tail:
        delays.append(tail)
    midpoint = (len(delays) + 1) // 2
    forward_delays, return_delays = delays[:midpoint], delays[midpoint:]

    m = Module(f"clock_hp{half_period_rt}rt")

    def place(x: int, z: int, block: Block, net: str = "clk_out") -> None:
        m.set_block((x, 0, z), Block.glass())
        m.set_block((x, 1, z), block, net=net)

    # Subtraction implements enable AND NOT feedback. A low rear input
    # holds the comparator off from initialization, even with a cold loop.
    place(0, 0, Block.repeater(Direction.EAST), "enable")
    place(1, 0, Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT))
    m.allow_net_coupling("enable", "clk_out")
    for x, delay in enumerate(forward_delays, start=2):
        place(x, 0, Block.repeater(Direction.EAST, delay=delay))

    turn = 2 + len(forward_delays)
    for z in range(4):
        place(turn, z, Block.dust())
    for i, x in enumerate(range(turn - 1, 1, -1)):
        block = Block.repeater(Direction.WEST, delay=return_delays[i]) if i < len(return_delays) else Block.dust()
        place(x, 3, block)
    for z in (3, 2):
        place(1, z, Block.dust())
    place(1, 1, Block.repeater(Direction.NORTH))

    out = Vec3(turn + 1, 1, 0)
    place(out.x, out.z, Block.dust())
    m.add_port("enable", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("clk", out, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
