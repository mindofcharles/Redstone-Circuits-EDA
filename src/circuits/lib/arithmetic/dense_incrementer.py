"""Vertically stacked binary incrementer with one half-adder per bit."""

from __future__ import annotations

from circuits.stdcells.library import build_default_stdcell_library
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3


def build_dense_incrementer(
    width: int,
    *,
    external_carry: bool = False,
    expose_cout: bool = False,
) -> Module:
    """Return ``sum = a + (cin if external_carry else 1)`` modulo ``2**width``.

    Alternating slices mirror the half-adder so its carry lands beside the
    next slice's carry input. A pair of torches raises the carry four blocks.
    """
    if width < 1:
        raise ValueError("width must be >= 1")

    half_adder = build_default_stdcell_library().get("HA").module
    right_edge = half_adder.ports["cout"].pos.x
    m = Module(f"dense_incrementer_{width}")
    inputs: list[Vec3] = []
    input_dirs: list[Direction] = []
    outputs: list[Vec3] = []
    cin_port: tuple[Vec3, Direction] | None = None
    cout_port: tuple[Vec3, Direction] | None = None

    for bit in range(width):
        mirror = bit % 2 == 1
        name = f"half_adder_{bit}"
        inst = m.place(
            half_adder, at=(right_edge if mirror else 0, 4 * bit, 0), mirror_x=mirror, name=name
        )
        a = inst.port("a")
        b = inst.port("b")
        cout = inst.port("cout")
        assert a.signal_dir is not None and b.signal_dir is not None and cout.signal_dir is not None
        inputs.append(a.pos)
        input_dirs.append(a.signal_dir)

        carry = f"carry_{bit}"
        carry_input = b.pos.offset(b.signal_dir.opposite)
        if bit == 0:
            if external_carry:
                cin_port = (b.pos, b.signal_dir)
            else:
                m.set_block(carry_input, Block.redstone_block(), net=carry)
                m.allow_net_coupling(carry, f"{name}.in_b")
        else:
            m.set_block(carry_input.down(), Block.glass())
            m.set_block(carry_input, Block.dust(), net=carry)
            m.allow_net_coupling(carry, f"{name}.in_b")

        if bit + 1 < width:
            next_carry = f"carry_{bit + 1}"
            inverse = f"not_{next_carry}"
            tower = cout.pos.offset(cout.signal_dir)
            m.set_block(tower, Block.solid(), net=next_carry)
            m.set_block(tower.up(), Block.torch(), net=inverse)
            m.set_block(tower.up(2), Block.solid(), net=inverse)
            m.set_block(tower.up(3), Block.torch(), net=next_carry)
            m.set_block(tower.up(4), Block.solid(), net=next_carry)
            m.allow_net_coupling(f"{name}.cout", next_carry)
            m.allow_net_coupling(next_carry, inverse)
        elif expose_cout:
            cout_port = (cout.pos, cout.signal_dir)

        output = inst.port("sum").pos.offset(Direction.NORTH)
        output_net = f"sum_{bit}"
        m.set_block(output.down(), Block.glass())
        m.set_block(output, Block.repeater(Direction.NORTH, delay=1), net=output_net)
        m.allow_net_coupling(f"{name}.sum", output_net)
        outputs.append(output)

    m.add_bus("a", inputs, PortDirection.INPUT, signal_dirs=input_dirs)
    if cin_port is not None:
        m.add_port("cin", cin_port[0], PortDirection.INPUT, signal_dir=cin_port[1])
    m.add_bus("sum", outputs, PortDirection.OUTPUT, signal_dir=Direction.NORTH)
    if cout_port is not None:
        m.add_port("cout", cout_port[0], PortDirection.OUTPUT, signal_dir=cout_port[1])
    return m
