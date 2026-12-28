"""Ultra-compact, GLASS-shielded 3D Redstone standard cells for automated 3D PnR.

Every cell follows uniform design rules so the 3D placer and router can pack them
tightly (down to ``Y = 2`` vertical pitch with zero air gap):

- Pure structural base layers use ``GLASS`` (non-conductive, supports dust, repeaters,
  and comparators in Minecraft Java Edition 1.14+ / 1.21.1) so cells stacked directly
  above never cut lower dust lines or leak vertical power.
- Every input pin enters through an isolating ``REPEATER`` or ``TARGET`` block (accepting
  any dust strength ``1..15`` with zero backfeed).
- Every output pin exits at full signal strength ``15`` on an outer boundary face.
"""

from __future__ import annotations

from rsceda.eda.stdcell import StdCell, StdCellLibrary
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, BlockType, ComparatorMode, Direction


def _add_needed_glass_floors(m: Module) -> None:
    """Place ``GLASS`` strictly beneath blocks that require a top-supporting floor."""
    for pos, blk in list(m._blocks.items()):
        if blk.kind in (BlockType.DUST, BlockType.REPEATER, BlockType.COMPARATOR):
            below = pos.down()
            if below not in m._blocks:
                m.set_block(below, Block.glass())


def _cell_buf() -> StdCell:
    """2x2x1 diode buffer: ``out = a`` (1 rt)."""
    m = Module("sc_buf")
    m.set_block((0, 0, 0), Block.glass())
    m.set_block((1, 0, 0), Block.glass())
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="sig")
    m.set_block((1, 1, 0), Block.dust(), net="sig")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (1, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return StdCell("BUF", m, logic_fn=lambda i: {"out": i["a"]})


def _cell_not() -> StdCell:
    """3x2x1 inverter: ``out = ~a`` (2 rt, 1-wide, 2-tall)."""
    m = Module("sc_not")
    m.set_block((0, 0, 0), Block.glass())
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="in_a")
    m.set_block((1, 1, 0), Block.solid(), net="in_a")
    m.set_block((2, 1, 0), Block.torch(Direction.WEST), net="out")
    m.allow_net_coupling("in_a", "out")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (2, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return StdCell("NOT", m, logic_fn=lambda i: {"out": 1 - i["a"]})


def _cell_sub() -> StdCell:
    """2x2x2 Minecraft-native comparator inhibit gate: ``out = a & ~b`` (2 rt, 8 voxels)."""
    m = Module("sc_sub")
    m.set_block((0, 0, 0), Block.glass())
    m.set_block((1, 0, 0), Block.glass())
    m.set_block((1, 0, 1), Block.glass())
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="in_a")
    m.set_block((1, 1, 1), Block.repeater(Direction.NORTH, delay=1), net="in_b")
    m.set_block(
        (1, 1, 0),
        Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
        net="out",
    )
    m.allow_net_coupling("in_a", "out")
    m.allow_net_coupling("in_b", "out")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (1, 1, 1), PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_port("out", (1, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return StdCell("SUB", m, logic_fn=lambda i: {"out": i["a"] & (1 - i["b"])})


def _cell_or2() -> StdCell:
    """2x2x2 isolated 2-input OR gate: ``out = a | b`` (1 rt, 8 voxels)."""
    m = Module("sc_or2")
    m.set_block((0, 0, 0), Block.glass())
    m.set_block((1, 0, 0), Block.glass())
    m.set_block((1, 0, 1), Block.glass())
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="in_a")
    m.set_block((1, 1, 1), Block.repeater(Direction.NORTH, delay=1), net="in_b")
    m.set_block((1, 1, 0), Block.dust(), net="out")
    m.allow_net_coupling("in_a", "out")
    m.allow_net_coupling("in_b", "out")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (1, 1, 1), PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_port("out", (1, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return StdCell("OR2", m, logic_fn=lambda i: {"out": i["a"] | i["b"]})


def _cell_nor2() -> StdCell:
    """3x2x2 isolated 2-input NOR gate: ``out = ~(a | b)`` (2 rt, 12 voxels)."""
    m = Module("sc_nor2")
    m.set_block((0, 0, 0), Block.glass())
    m.set_block((1, 0, 1), Block.glass())
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="in_a")
    m.set_block((1, 1, 1), Block.repeater(Direction.NORTH, delay=1), net="in_b")
    m.set_block((1, 1, 0), Block.solid(), net="or_bus")
    m.set_block((2, 1, 0), Block.torch(Direction.WEST), net="out")
    m.allow_net_coupling("in_a", "or_bus")
    m.allow_net_coupling("in_b", "or_bus")
    m.allow_net_coupling("or_bus", "out")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (1, 1, 1), PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_port("out", (2, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return StdCell("NOR2", m, logic_fn=lambda i: {"out": 1 - (i["a"] | i["b"])})


def _cell_and2() -> StdCell:
    """3x2x3 2-tall matched-delay 2-input AND gate: ``out = a & b`` (3 rt, 18 voxels)."""
    m = Module("sc_and2")
    for x in range(3):
        m.set_block((x, 0, 0), Block.glass())
    m.set_block((2, 0, 1), Block.glass())
    m.set_block((0, 0, 2), Block.glass())

    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="in_a")
    m.set_block((1, 1, 0), Block.repeater(Direction.EAST, delay=1), net="in_a")
    m.set_block(
        (2, 1, 0),
        Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
        net="out",
    )

    m.set_block((0, 1, 2), Block.repeater(Direction.EAST, delay=1), net="in_b")
    m.set_block((1, 1, 2), Block.solid(), net="in_b")
    m.set_block((2, 1, 2), Block.torch(Direction.WEST), net="nb")
    m.set_block((2, 1, 1), Block.dust(), net="nb")

    m.allow_net_coupling("in_a", "out")
    m.allow_net_coupling("in_b", "nb")
    m.allow_net_coupling("nb", "out")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (2, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return StdCell("AND2", m, logic_fn=lambda i: {"out": i["a"] & i["b"]})


def _cell_nand2() -> StdCell:
    """3x2x3 2-tall 2-input NAND gate: ``out = ~(a & b)`` (2 rt, 18 voxels)."""
    m = Module("sc_nand2")
    m.set_block((0, 0, 0), Block.glass())
    m.set_block((2, 0, 1), Block.glass())
    m.set_block((0, 0, 2), Block.glass())

    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="in_a")
    m.set_block((1, 1, 0), Block.solid(), net="in_a")
    m.set_block((2, 1, 0), Block.torch(Direction.WEST), net="out")

    m.set_block((0, 1, 2), Block.repeater(Direction.EAST, delay=1), net="in_b")
    m.set_block((1, 1, 2), Block.solid(), net="in_b")
    m.set_block((2, 1, 2), Block.torch(Direction.WEST), net="out")

    m.set_block((2, 1, 1), Block.dust(), net="out")

    m.allow_net_coupling("in_a", "out")
    m.allow_net_coupling("in_b", "out")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (2, 1, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return StdCell("NAND2", m, logic_fn=lambda i: {"out": 1 - (i["a"] & i["b"])})


def _cell_xor2() -> StdCell:
    """5x3x3 compact isolated 2-input XOR gate: ``out = a ^ b`` (4 rt, 45 voxels)."""
    m = Module("sc_xor2")
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="in_a")
    m.set_block((0, 1, 2), Block.repeater(Direction.EAST, delay=1), net="in_b")
    m.set_block((1, 1, 0), Block.solid(), net="in_a")
    m.set_block((1, 1, 1), Block.solid(), net="nand_bus")
    m.set_block((1, 1, 2), Block.solid(), net="in_b")
    m.set_block((1, 2, 0), Block.torch(Direction.DOWN), net="nand_bus")
    m.set_block((1, 2, 1), Block.dust(), net="nand_bus")
    m.set_block((1, 2, 2), Block.torch(Direction.DOWN), net="nand_bus")

    m.set_block((2, 1, 0), Block.repeater(Direction.EAST, delay=2), net="a_dly")
    m.set_block((2, 1, 1), Block.torch(Direction.WEST), net="and_sig")
    m.set_block((2, 1, 2), Block.repeater(Direction.EAST, delay=2), net="b_dly")

    m.set_block((3, 1, 0), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net="xor_a")
    m.set_block((3, 1, 1), Block.dust(), net="and_sig")
    m.set_block((3, 1, 2), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net="xor_b")
    # Unpowered cut block preventing diagonal dust (3,1,1) -> (4,2,1).
    m.set_block((3, 2, 1), Block.solid())

    m.set_block((4, 1, 0), Block.solid(), net="xor_a")
    m.set_block((4, 1, 2), Block.solid(), net="xor_b")
    m.set_block((4, 2, 0), Block.dust(), net="out")
    m.set_block((4, 2, 1), Block.dust(), net="out")
    m.set_block((4, 2, 2), Block.dust(), net="out")
    _add_needed_glass_floors(m)

    m.allow_net_coupling("in_a", "nand_bus")
    m.allow_net_coupling("in_b", "nand_bus")
    m.allow_net_coupling("in_a", "a_dly")
    m.allow_net_coupling("in_b", "b_dly")
    m.allow_net_coupling("a_dly", "xor_a")
    m.allow_net_coupling("b_dly", "xor_b")
    m.allow_net_coupling("and_sig", "xor_a")
    m.allow_net_coupling("and_sig", "xor_b")
    m.allow_net_coupling("xor_a", "out")
    m.allow_net_coupling("xor_b", "out")
    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (4, 2, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return StdCell("XOR2", m, logic_fn=lambda i: {"out": i["a"] ^ i["b"]})


def _cell_mux2() -> StdCell:
    """5x2x3 2-tall isolated 2-to-1 MUX: ``out = b if sel else a`` (30 voxels, 80% occ)."""
    m = Module("sc_mux2")
    # Path A along z=0: a & ~sel
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="in_a")
    m.set_block((1, 1, 0), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net="a_term")
    m.set_block((2, 1, 0), Block.dust(), net="a_term")
    m.set_block((3, 1, 0), Block.repeater(Direction.EAST, delay=1), net="out")
    m.set_block((4, 1, 0), Block.dust(), net="out")

    # Select and inverted select along z=1..2
    m.set_block((0, 1, 2), Block.repeater(Direction.EAST, delay=1), net="sel")
    m.set_block((1, 1, 2), Block.dust(), net="sel")
    m.set_block((1, 1, 1), Block.repeater(Direction.NORTH, delay=1), net="sel")
    m.set_block((2, 1, 2), Block.target(), net="sel")
    m.set_block((3, 1, 2), Block.torch(Direction.WEST), net="not_sel")
    m.set_block((3, 1, 1), Block.dust(), net="not_sel")

    # Path B from South (4,1,2) -> COMP_N(SUB) at (4,1,1) [b & sel] -> DUST(4,1,0) [out]
    # Keep comparator on distinct net "b_term" so routed "out" wires can never feed its subtract side!
    m.set_block((4, 1, 2), Block.repeater(Direction.NORTH, delay=1), net="in_b")
    m.set_block((4, 1, 1), Block.comparator(Direction.NORTH, ComparatorMode.SUBTRACT), net="b_term")
    _add_needed_glass_floors(m)

    m.allow_net_coupling("in_a", "a_term")
    m.allow_net_coupling("sel", "a_term")
    m.allow_net_coupling("a_term", "out")
    m.allow_net_coupling("sel", "not_sel")
    m.allow_net_coupling("not_sel", "b_term")
    m.allow_net_coupling("in_b", "b_term")
    m.allow_net_coupling("b_term", "out")

    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("sel", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (4, 1, 2), PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_port("out", (4, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return StdCell("MUX2", m, logic_fn=lambda i: {"out": i["b"] if i["sel"] else i["a"]})


def _cell_half_adder() -> StdCell:
    """6x3x3 3-tall isolated 3D HalfAdder: ``sum = a ^ b``, ``cout = a & b`` (54 voxels)."""
    m = Module("sc_ha")
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="in_a")
    m.set_block((0, 1, 2), Block.repeater(Direction.EAST, delay=1), net="in_b")
    m.set_block((1, 1, 0), Block.solid(), net="in_a")
    m.set_block((1, 1, 1), Block.solid(), net="nand_bus")
    m.set_block((1, 1, 2), Block.solid(), net="in_b")
    m.set_block((1, 2, 0), Block.torch(Direction.DOWN), net="nand_bus")
    m.set_block((1, 2, 1), Block.dust(), net="nand_bus")
    m.set_block((1, 2, 2), Block.torch(Direction.DOWN), net="nand_bus")

    m.set_block((2, 1, 0), Block.repeater(Direction.EAST, delay=2), net="a_dly")
    m.set_block((2, 1, 1), Block.torch(Direction.WEST), net="and_sig")
    m.set_block((2, 1, 2), Block.repeater(Direction.EAST, delay=2), net="b_dly")

    m.set_block((3, 1, 0), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net="sum_a")
    m.set_block((3, 1, 1), Block.dust(), net="and_sig")
    m.set_block((3, 1, 2), Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT), net="sum_b")

    # Zero-crosstalk crossover: REPEATER(NORTH) at (4,2,1) sits directly over TARGET(4,1,1) [and_sig].
    m.set_block((4, 1, 0), Block.solid(), net="sum_a")
    m.set_block((4, 1, 1), Block.target(), net="and_sig")
    m.set_block((4, 1, 2), Block.solid(), net="sum_b")
    m.set_block((4, 2, 0), Block.dust(), net="sum")
    m.set_block((4, 2, 1), Block.repeater(Direction.NORTH, delay=1), net="sum")
    m.set_block((4, 2, 2), Block.dust(), net="sum_b")
    m.set_block((5, 1, 1), Block.repeater(Direction.EAST, delay=1), net="cout")
    _add_needed_glass_floors(m)

    m.allow_net_coupling("in_a", "nand_bus")
    m.allow_net_coupling("in_b", "nand_bus")
    m.allow_net_coupling("in_a", "a_dly")
    m.allow_net_coupling("in_b", "b_dly")
    m.allow_net_coupling("a_dly", "sum_a")
    m.allow_net_coupling("b_dly", "sum_b")
    m.allow_net_coupling("and_sig", "sum_a")
    m.allow_net_coupling("and_sig", "sum_b")
    m.allow_net_coupling("sum_a", "sum")
    m.allow_net_coupling("sum_b", "sum")
    m.allow_net_coupling("and_sig", "cout")

    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("b", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("sum", (4, 2, 0), PortDirection.OUTPUT, signal_dir=Direction.NORTH)
    m.add_port("cout", (5, 1, 1), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return StdCell(
        "HA",
        m,
        logic_fn=lambda i: {"sum": i["a"] ^ i["b"], "cout": i["a"] & i["b"]},
    )


def _cell_dff() -> StdCell:
    """5x2x3 2-tall rising-edge master-slave D flip-flop (30 voxels)."""
    m = Module("sc_dff")
    # Data path along z=0
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="d_in")
    m.set_block((1, 1, 0), Block.repeater(Direction.EAST, delay=1), net="master")
    m.set_block((2, 1, 0), Block.dust(), net="master")
    m.set_block((3, 1, 0), Block.repeater(Direction.EAST, delay=1), net="master")
    m.set_block((4, 1, 0), Block.repeater(Direction.EAST, delay=1), net="q_out")

    # Clock locking path along z=1..2
    m.set_block((0, 1, 2), Block.repeater(Direction.EAST, delay=1), net="clk")
    m.set_block((1, 1, 2), Block.dust(), net="clk")
    m.set_block((1, 1, 1), Block.repeater(Direction.NORTH, delay=1), net="clk")
    m.set_block((2, 1, 2), Block.target(), net="clk")
    m.set_block((3, 1, 2), Block.torch(Direction.WEST), net="n_clk")
    m.set_block((4, 1, 2), Block.dust(), net="n_clk")
    m.set_block((4, 1, 1), Block.repeater(Direction.NORTH, delay=1), net="n_clk")
    _add_needed_glass_floors(m)

    m.allow_net_coupling("d_in", "master")
    m.allow_net_coupling("clk", "master")
    m.allow_net_coupling("master", "q_out")
    m.allow_net_coupling("n_clk", "q_out")

    m.add_port("d", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("clk", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("q", (4, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return StdCell("DFF", m, logic_fn=None)


def build_default_stdcell_library() -> StdCellLibrary:
    """Construct the default ultra-compact 3D Redstone standard cell library."""
    lib = StdCellLibrary("stdcells_3d_v1")
    for builder in (
        _cell_buf,
        _cell_not,
        _cell_sub,
        _cell_or2,
        _cell_nor2,
        _cell_and2,
        _cell_nand2,
        _cell_xor2,
        _cell_mux2,
        _cell_half_adder,
        _cell_dff,
    ):
        lib.register(builder())
    return lib
