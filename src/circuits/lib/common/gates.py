"""Primitive one-bit three-dimensional Redstone logic gates.

All two-input gates expose inputs ``a`` at (0, 1, 0) and ``b`` at (0, 1, 2),
and output ``out`` on y=1 at z=1 with ``signal_dir=Direction.EAST``.
Single-input gates expose ``in`` at (0, 1, 0) and ``out`` on y=1 at z=0.
"""

from __future__ import annotations

from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction


def build_buffer(delay: int = 1) -> Module:
    """Build a 1-bit Redstone diode buffer (delay 1..4 rt, length 3)."""
    m = Module(f"buffer_d{delay}")
    m.fill((0, 0, 0), (2, 0, 0), Block.solid())
    m.set_block((0, 1, 0), Block.dust(), net="sig")
    m.set_block((1, 1, 0), Block.repeater(Direction.EAST, delay=delay), net="sig")
    m.set_block((2, 1, 0), Block.dust(), net="sig")
    m.add_port("in", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (2, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_not_gate() -> Module:
    """Build a 1-bit NOT gate using a TARGET input block and wall torch (1 rt delay)."""
    m = Module("not_gate")
    m.fill((0, 0, 0), (3, 0, 0), Block.solid())
    m.set_block((0, 1, 0), Block.dust(), net="in")
    m.set_block((1, 1, 0), Block.target(), net="in")
    m.set_block((2, 1, 0), Block.torch(Direction.WEST), net="out")
    m.set_block((3, 1, 0), Block.dust(), net="out")
    m.add_port("in", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (3, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_or_gate() -> Module:
    """Build a compact 2-input OR gate with input-isolating repeaters (1 rt delay, 3x2x3)."""
    m = Module("or_gate")
    m.fill((0, 0, 0), (2, 0, 2), Block.solid())
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="in_a")
    m.set_block((0, 1, 2), Block.repeater(Direction.EAST, delay=1), net="in_b")
    m.set_block((1, 1, 0), Block.dust(), net="out")
    m.set_block((1, 1, 1), Block.dust(), net="out")
    m.set_block((1, 1, 2), Block.dust(), net="out")
    m.set_block((2, 1, 1), Block.dust(), net="out")
    m.allow_net_coupling("in_a", "out")
    m.allow_net_coupling("in_b", "out")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (2, 1, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_nor_gate() -> Module:
    """Build a 2-input NOR gate with input-isolating repeaters (2 rt delay)."""
    m = Module("nor_gate")
    m.fill((0, 0, 0), (4, 0, 2), Block.solid())
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="in_a")
    m.set_block((0, 1, 2), Block.repeater(Direction.EAST, delay=1), net="in_b")
    m.set_block((1, 1, 0), Block.dust(), net="or_bus")
    m.set_block((1, 1, 1), Block.dust(), net="or_bus")
    m.set_block((1, 1, 2), Block.dust(), net="or_bus")
    m.set_block((2, 1, 1), Block.target(), net="or_bus")
    m.set_block((3, 1, 1), Block.torch(Direction.WEST), net="out")
    m.set_block((4, 1, 1), Block.dust(), net="out")
    m.allow_net_coupling("in_a", "or_bus")
    m.allow_net_coupling("in_b", "or_bus")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (4, 1, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_and_gate() -> Module:
    """Build a classic 3-wide De Morgan 2-input AND gate (2 rt delay, output 15)."""
    m = Module("and_gate")
    m.fill((0, 0, 0), (3, 0, 2), Block.solid())
    m.set_block((0, 1, 0), Block.dust(), net="in_a")
    m.set_block((0, 1, 2), Block.dust(), net="in_b")
    m.set_block((1, 1, 0), Block.target(), net="in_a")
    m.set_block((1, 1, 1), Block.solid(), net="nand_bus")
    m.set_block((1, 1, 2), Block.target(), net="in_b")
    m.set_block((1, 2, 0), Block.torch(Direction.DOWN), net="nand_bus")
    m.set_block((1, 2, 1), Block.dust(), net="nand_bus")
    m.set_block((1, 2, 2), Block.torch(Direction.DOWN), net="nand_bus")
    m.set_block((2, 1, 1), Block.torch(Direction.WEST), net="out")
    m.set_block((3, 1, 1), Block.dust(), net="out")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (3, 1, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_nand_gate() -> Module:
    """Build a 3-wide 2-input NAND gate with buffered y=1 output (2 rt delay)."""
    m = Module("nand_gate")
    m.fill((0, 0, 0), (3, 0, 2), Block.solid())
    m.set_block((0, 1, 0), Block.dust(), net="in_a")
    m.set_block((0, 1, 2), Block.dust(), net="in_b")
    m.set_block((1, 1, 0), Block.target(), net="in_a")
    m.set_block((1, 1, 1), Block.solid(), net="nand_bus")
    m.set_block((1, 1, 2), Block.target(), net="in_b")
    m.set_block((1, 2, 0), Block.torch(Direction.DOWN), net="nand_bus")
    m.set_block((1, 2, 1), Block.dust(), net="nand_bus")
    m.set_block((1, 2, 2), Block.torch(Direction.DOWN), net="nand_bus")
    m.set_block((2, 1, 1), Block.repeater(Direction.EAST, delay=1), net="out")
    m.set_block((3, 1, 1), Block.dust(), net="out")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (3, 1, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_xor_gate() -> Module:
    """Build a compact 6x3x3 matched-delay 2-input XOR gate (3 rt delay).

    Computes ``(a - (a AND b)) OR (b - (a AND b))`` using two parallel subtract
    comparators sharing a central ``a AND b`` lane on z=1, eliminating any elevated
    bridge and cutting both length and latency by more than half.

    Inputs ``a`` at (0, 1, 0) and ``b`` at (0, 1, 2); output ``out`` at (5, 1, 1).
    """
    m = Module("xor_gate")
    m.fill((0, 0, 0), (5, 0, 2), Block.solid())

    # Shared input capture + De Morgan AND stage (x=0..2, 2 rt)
    m.set_block((0, 1, 0), Block.dust(), net="in_a")
    m.set_block((0, 1, 2), Block.dust(), net="in_b")
    m.set_block((1, 1, 0), Block.target(), net="in_a")
    m.set_block((1, 1, 1), Block.solid(), net="nand_bus")
    m.set_block((1, 1, 2), Block.target(), net="in_b")
    m.set_block((1, 2, 0), Block.torch(Direction.DOWN), net="nand_bus")
    m.set_block((1, 2, 1), Block.dust(), net="nand_bus")
    m.set_block((1, 2, 2), Block.torch(Direction.DOWN), net="nand_bus")

    # Delay-matched rails (2 rt) flanking central (a AND b) wall torch (2 rt)
    m.set_block((2, 1, 0), Block.repeater(Direction.EAST, delay=2), net="a_dly")
    m.set_block((2, 1, 1), Block.torch(Direction.WEST), net="and_sig")
    m.set_block((2, 1, 2), Block.repeater(Direction.EAST, delay=2), net="b_dly")

    # Parallel subtract comparators: (a - a&b) and (b - a&b) sharing (3, 1, 1)
    m.set_block((3, 1, 0), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net="out")
    m.set_block((3, 1, 1), Block.dust(), net="and_sig")
    m.set_block((3, 1, 2), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net="out")

    # Wired-OR output merge on x=4..5 (x=4, z=1 stays air to isolate and_sig)
    m.set_block((4, 1, 0), Block.dust(), net="out")
    m.set_block((4, 1, 2), Block.dust(), net="out")
    m.set_block((5, 1, 0), Block.dust(), net="out")
    m.set_block((5, 1, 1), Block.dust(), net="out")
    m.set_block((5, 1, 2), Block.dust(), net="out")

    m.allow_net_coupling("in_a", "a_dly")
    m.allow_net_coupling("in_b", "b_dly")
    m.allow_net_coupling("a_dly", "out")
    m.allow_net_coupling("b_dly", "out")
    m.allow_net_coupling("and_sig", "out")

    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (5, 1, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_xnor_gate() -> Module:
    """Build a compact 9x3x3 2-input XNOR gate (XOR followed by a TARGET inverter)."""
    m = Module("xnor_gate")
    xor = m.place(build_xor_gate(), at=(0, 0, 0), name="xor")
    m.fill((6, 0, 1), (8, 0, 1), Block.solid())
    m.set_block((6, 1, 1), Block.target(), net="xor.out")
    m.set_block((7, 1, 1), Block.torch(Direction.WEST), net="out")
    m.set_block((8, 1, 1), Block.dust(), net="out")
    m.add_port("a", xor.port_pos("a"), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", xor.port_pos("b"), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (8, 1, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m
