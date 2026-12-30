"""Lowest slice of the dense ALU with a shared half-adder."""

from rsceda.hdl.module import Module
from rsceda.sim.types import Block, Direction, Vec3


def place_decoded_lsb(
    m: Module,
    half_adder: Module,
    inhibit: Module,
    width: int,
) -> tuple[Vec3, Vec3]:
    """Place bit zero, returning its B input and carry output.

    The decoded logic operations use the original B input. The low sum
    for ADD and SUB is also A XOR B, since SUB inverts B and adds one.
    The first carry is (A AND B) OR (is_sub AND NOT B).
    """
    m.place(half_adder, at=(7, 0, 1), name="ha1_0")
    m.place(inhibit, at=(1, 0, 4), mirror_z=True, name="carry_inhibit")

    for net, other in (
        ("a_0", "ha1_0.in_a"),
        ("b_0", "ha1_0.in_b"),
        ("b_0", "carry_inhibit.in_b"),
        ("is_sub", "carry_inhibit.in_a"),
        ("ha1_0.sum", "p_0"),
        ("ha1_0.cout", "g_0"),
        ("carry_inhibit.out", "carry_extra"),
        ("g_0", "c_1"),
        ("carry_extra", "c_1"),
        ("p_0", "s_0"),
    ):
        m.allow_net_coupling(net, other)

    def wire(x: int, y: int, z: int, net: str, repeater: Direction | None = None) -> None:
        m.set_block((x, y - 1, z), Block.glass())
        m.set_block((x, y, z), Block.dust() if repeater is None else Block.repeater(repeater), net=net)

    for x in range(7):
        wire(x, 1, 0, "a_0", Direction.EAST if x == 0 else None)
    wire(6, 1, 1, "a_0")
    for x in range(6):
        wire(x, 1, 2, "b_0", Direction.EAST if x == 0 else None)
    wire(5, 1, 3, "b_0")
    wire(6, 1, 3, "b_0")
    wire(-1, 1, 4, "is_sub", Direction.EAST)
    wire(0, 1, 4, "is_sub")

    # The two XOR output gates share one source, with a raised crossover
    # above the AND output's tap at (15, 2, 0).
    wire(11, 2, 0, "p_0")
    wire(12, 2, 0, "p_0")
    for x in range(12, 17):
        wire(x, 3, 1, "p_0")
    # Step around the approach to the AND-enable repeater at (17, 2, -1).
    for x in range(16, 20):
        wire(x, 3, 2, "p_0")
    m.set_block((19, 2, 1), Block.solid(), net="p_0")
    m.set_block((19, 3, 1), Block.dust(), net="p_0")
    wire(19, 2, 0, "s_0")
    m.set_block((15, 3, 0), Block.solid())

    # The half-adder's AND output feeds the result gate and an isolated
    # branch to the carry merge. The subtract-only carry uses the back rail.
    m.set_block((13, 1, 2), Block.solid(), net="g_0")
    wire(14, 1, 2, "g_0", Direction.EAST)
    m.set_block((15, 1, 2), Block.solid(), net="g_0")
    wire(15, 1, 1, "g_0", Direction.NORTH)
    m.set_block((15, 1, 0), Block.solid(), net="g_0")
    m.set_block((15, 2, 0), Block.dust(), net="g_0")
    wire(16, 1, 2, "g_0", Direction.EAST)
    for x in range(17, 22):
        wire(x, 1, 2, "c_1")

    m.set_block((3, 1, 4), Block.solid(), net="carry_extra")
    for x in range(3, 22):
        wire(x, 1, 5, "carry_extra", Direction.EAST if x in (4, 13) else None)
    wire(21, 1, 4, "carry_extra", Direction.NORTH)
    wire(21, 1, 3, "c_1")
    wire(22, 1, 2, "c_1", Direction.EAST)

    carry = Vec3(22, 1, 2)
    if width > 1:
        for y in range(1, 6):
            block = Block.solid() if y % 2 else Block.torch(Direction.DOWN)
            m.set_block((23, y, 2), block, net="c_1")
        carry = Vec3(23, 5, 2)
    return Vec3(0, 1, 2), carry
