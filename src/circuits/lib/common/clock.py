"""Enable-controlled Redstone clock generator for sequential circuits."""

from __future__ import annotations

from circuits.lib.common.gates import build_and_gate, build_not_gate
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction


def build_clock_generator(half_period_rt: int = 6) -> Module:
    """Build an enable-controlled Redstone clock with configurable half-period.

    When ``enable == 0``, ``clk`` is held steadily LOW (0) and the oscillator stops.
    When ``enable == 1``, ``clk`` oscillates cleanly with period ``2 * half_period_rt``
    Redstone ticks (minimum ``half_period_rt = 4`` to stay well clear of torch burnout).

    Input: ``enable`` at (0, 1, 0) (``signal_dir=EAST``).
    Output: ``clk`` at the East output terminal (``signal_dir=EAST``).
    """
    if half_period_rt < 4:
        raise ValueError("half_period_rt must be at least 4 to prevent torch burnout")

    # Loop delay = NOT (1 rt) + AND (2 rt) + sum(rep_delays) = half_period_rt.
    rem = half_period_rt - 3
    rep_delays: list[int] = []
    while rem > 0:
        d = min(4, rem)
        rep_delays.append(d)
        rem -= d

    m = Module(f"clock_hp{half_period_rt}rt")
    m.place(build_and_gate(), at=(5, 0, 0), name="gate_and")
    m.place(build_not_gate(), at=(0, 0, 2), name="fb_not")

    m.fill((0, 0, 0), (4, 0, 0), Block.solid(), allow_shared_solid=True)
    for x in range(5):
        m.set_block((x, 1, 0), Block.dust(), net="enable")
    m.allow_net_coupling("enable", "gate_and.in_a")

    m.set_block((4, 0, 2), Block.solid(), allow_shared_solid=True)
    m.set_block((4, 1, 2), Block.dust(), net="fb_inv")
    m.allow_net_coupling("fb_not.out", "fb_inv")
    m.allow_net_coupling("fb_inv", "gate_and.in_b")

    if len(rep_delays) == 1:
        east_reps: list[int] = []
        west_reps = list(rep_delays)
    else:
        mid = len(rep_delays) // 2
        east_reps = rep_delays[:mid]
        west_reps = rep_delays[mid:]

    # Forward East leg along z = 1
    ex = 9
    for d in east_reps:
        m.set_block((ex, 0, 1), Block.solid(), allow_shared_solid=True)
        m.set_block((ex, 1, 1), Block.repeater(Direction.EAST, delay=d), net="clk_out")
        ex += 1
    m.set_block((ex, 0, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((ex, 1, 1), Block.dust(), net="clk_out")
    x_turn = ex
    m.set_block((ex + 1, 0, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((ex + 1, 1, 1), Block.dust(), net="clk_out")
    x_clk_port = ex + 1
    m.allow_net_coupling("gate_and.out", "clk_out")

    # Turn South at x_turn from z = 2 to z = 4
    for z in (2, 3, 4):
        m.set_block((x_turn, 0, z), Block.solid(), allow_shared_solid=True)
        m.set_block((x_turn, 1, z), Block.dust(), net="clk_out")

    # Return West leg along z = 4 from x_turn - 1 down to -1
    wx = x_turn - 1
    rep_idx = 0
    dist_w = 4
    while wx >= -1:
        m.set_block((wx, 0, 4), Block.solid(), allow_shared_solid=True)
        remaining_reps = len(west_reps) - rep_idx
        slots_left = wx
        if remaining_reps > 0 and wx >= 0 and (dist_w >= 5 or remaining_reps >= slots_left + 1):
            m.set_block(
                (wx, 1, 4),
                Block.repeater(Direction.WEST, delay=west_reps[rep_idx]),
                net="clk_out",
            )
            rep_idx += 1
            dist_w = 0
        else:
            m.set_block((wx, 1, 4), Block.dust(), net="clk_out")
            dist_w += 1
        wx -= 1
    assert rep_idx == len(west_reps)

    for z in (3, 2):
        m.set_block((-1, 0, z), Block.solid(), allow_shared_solid=True)
        m.set_block((-1, 1, z), Block.dust(), net="clk_out")
    m.allow_net_coupling("clk_out", "fb_not.in")

    m.add_port("enable", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("clk", (x_clk_port, 1, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
