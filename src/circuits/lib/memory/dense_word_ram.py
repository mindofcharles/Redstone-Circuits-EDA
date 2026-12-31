"""Dense 32-bit word RAM with four independently writable byte lanes."""

from __future__ import annotations

from circuits.lib.memory.dense_binary_ram import build_dense_binary_ram
from rsceda.hdl.blade_tiler import place_z_torch_lane
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3


def _place_shared_clock(m: Module, pins: list[Vec3]) -> Vec3:
    x = pins[0].x
    taps = [p.z - 3 for p in pins]
    refresh = {z - 1 for z in taps[1:]}
    start = taps[0] - 2
    net = "clock"
    for z in range(start, taps[-1] + 1):
        m.set_block((x, -3, z), Block.glass())
        block = Block.repeater(Direction.SOUTH) if z == start or z in refresh else Block.dust()
        m.set_block((x, -2, z), block, net=net)

    # Each successive tap traverses one more repeater along the trunk.
    # The lead-in delay compensates so all four write clocks rise together.
    for byte, (pin, z) in enumerate(zip(pins, taps, strict=True)):
        for step in (Vec3(x + 1, -1, z), Vec3(x, 0, z), Vec3(x, 1, z + 1)):
            m.set_block(step.down(), Block.glass())
            m.set_block(step, Block.dust(), net=net)
        entry = pin.offset(Direction.NORTH)
        m.set_block(entry.down(), Block.glass())
        m.set_block(entry, Block.repeater(Direction.SOUTH, delay=4 - byte), net=net)
        m.allow_net_coupling(net, m._nets[pin])
    return Vec3(x, -2, start)


def build_dense_word_ram(num_words: int) -> Module:
    """Store 32-bit words behind one address and a four-bit byte-write mask.

    On a rising edge of ``clk``, the selected word captures the bytes enabled
    by ``byte_we``. Bit 0 controls the least-significant byte. The ``rdata`` bus
    reads the addressed word independently of the write mask.
    """
    blade = build_dense_binary_ram(num_words, 8)
    bounds = blade.bounds()
    assert bounds is not None
    lo, hi = bounds
    # Three blocks between blades leave space for the isolated clock rise.
    pitch = hi.z - lo.z + 4

    m = Module(f"dense_word_ram_{num_words}")
    lanes = [m.place(blade, at=(0, 0, i * pitch), name=f"byte{i}") for i in range(4)]
    addr = []
    for bit, pin in enumerate(blade.buses["addr"].positions):
        pin_nets = [m._nets[lane.bus_positions("addr")[bit]] for lane in lanes]
        addr.append(place_z_torch_lane(
            m, x=pin.x, z_in=pin.z, num_banks=len(lanes), z_pitch=pitch,
            net=f"address_{bit}", target_nets=pin_nets,
        ))

    clock = _place_shared_clock(m, [lane.port_pos("clk") for lane in lanes])
    m.add_port("clk", clock, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("addr", addr, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("byte_we", [lane.port_pos("we") for lane in lanes], PortDirection.INPUT, signal_dir=Direction.SOUTH)
    for name, direction in (("wdata", PortDirection.INPUT), ("rdata", PortDirection.OUTPUT)):
        pins = [pin for lane in lanes for pin in lane.bus_positions(name)]
        m.add_bus(name, pins, direction, signal_dir=Direction.SOUTH)
    return m


__all__ = ["build_dense_word_ram"]
