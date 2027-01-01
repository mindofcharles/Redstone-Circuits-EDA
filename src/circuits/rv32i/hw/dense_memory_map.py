"""Address decoding, byte writes and read-only data for the dense RV32I datapath."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from circuits.lib.memory import build_dense_binary_rom
from circuits.lib.mux import build_dense_mux
from circuits.rv32i.hw.control_tables import _build_bmask_rom_words, _build_mem_rom_words
from circuits.rv32i.hw.dense_memory import _place_store_and_ram
from circuits.rv32i.hw.mem_align import build_rv32i_load_align
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import Module, PlacedInstance, PortDirection
from rsceda.sim.types import Block, Direction, Vec3


@lru_cache(maxsize=1)
def _build_memory_decoder() -> Module:
    # The existing high-address table uses an active-low RAM select.
    # Convert it to a one-hot read selection and gate writes with bit 5.
    read = [bits ^ 1 for bits in _build_mem_rom_words()]
    disabled = [bits & 0b11 for bits in read]
    enabled = [bits | ((bits & 1) << 4) for bits in read]
    m = Module("rv32i_memory_decoder")
    region = m.place(build_dense_binary_rom(disabled + enabled, 5), name="region")
    mask = m.place(
        build_dense_binary_rom(_build_bmask_rom_words(), 4, has_enable=True),
        at=(region.bounds()[1].x + 10, 0, 0), name="byte_mask",
    )
    addr = MacroPin.from_bus(region, "addr", m)
    flags = MacroPin.from_bus(region, "data", m)
    key = MacroPin.from_bus(mask, "addr", m)
    lanes = MacroPin.from_bus(mask, "data", m)
    enable = MacroPin.from_port(mask, "en", m)
    for name, pins, direction in (
        ("addr_hi", addr[:5], PortDirection.INPUT), ("byte_offset", key[:2], PortDirection.INPUT),
        ("funct3_lo", key[2:], PortDirection.INPUT), ("read_sel", flags[:2], PortDirection.OUTPUT),
        ("byte_we", lanes, PortDirection.OUTPUT),
    ):
        m.add_bus(name, [pin.pos for pin in pins], direction, signal_dirs=[pin.signal_dir for pin in pins])
    for name, pin, direction in (
        ("store_enable", addr[5], PortDirection.INPUT),
        ("io_we", flags[2], PortDirection.OUTPUT),
        ("halt_set", flags[3], PortDirection.OUTPUT),
    ):
        m.add_port(name, pin.pos, direction, signal_dir=pin.signal_dir)
    keepout = io_keepout(
        input_pins=[(pin.pos, pin.signal_dir) for pin in addr],
        output_pins=[(pin.pos, pin.signal_dir) for pin in (*flags[:4], *lanes)],
    )
    # These selector pins are driven inside the memory stage. Leave the
    # neighboring enable terminal clear for its separate write-gate route.
    keepout.update(pin.pos.offset(pin.signal_dir.opposite) for pin in key)
    route = run_macro_flow(
        m,
        [MacroNet("ram_write", flags[4], [enable])],
        keepout=keepout,
        config=MacroFlowConfig.fixed_margin(2, 1, 2, margin_y_bottom=2, max_iters=16, max_expansions=100_000),
    )
    if not route.success:
        raise RuntimeError(f"RV32I memory decoder routing failed: {route}")
    return route.module


def build_rv32i_dense_memory_map(
    ram_words: int = 32, *, rodata: Sequence[int] = (),
) -> Module:
    """Build the RAM, read-only data and memory-mapped I/O stage.

    ``addr`` carries the low word-index bits and ``byte_offset`` carries
    the two low byte-address bits. Supply address bits 31, 28, 20, 16
    and 15 in that order on ``addr_hi``, and the instruction's function
    on ``funct3``. ``store_enable`` gates byte writes and the memory-mapped
    strobes. The rising ``clk`` edge writes RAM. ``io_we`` and ``halt_set``
    select UART and finisher stores for the processor. Reads pass through
    one alignment unit after RAM and read-only data selection.
    """
    m = Module("rv32i_dense_memory_map")
    store, ram, nets = _place_store_and_ram(m, ram_words)
    _, ram_hi = ram.bounds()
    read = m.place(
        build_dense_mux(3, 32, strict_select=True), at=(ram_hi.x + 10, ram_hi.y - 5, 5),
        rot_cw=1, mirror_z=True, name="read_source",
    )
    read_face = read.bus_positions("y")[0]
    load = m.place(
        build_rv32i_load_align(), at=(read_face.x + 10, read_face.y - 1, read_face.z), name="load",
    )
    decoder = m.place(_build_memory_decoder(), at=(ram_hi.x + 12, 3, -36), name="decoder")

    def pins(inst: PlacedInstance, name: str) -> list[MacroPin]:
        return MacroPin.from_bus(inst, name, m)

    def wire(source: list[MacroPin], sink: list[MacroPin], label: str) -> None:
        nets.extend(MacroNet(f"{label}_{i}", a, [b]) for i, (a, b) in enumerate(zip(source, sink, strict=True)))

    wire(pins(ram, "rdata"), pins(read, "b"), "ram_read")
    wire(pins(read, "y"), pins(load, "raw"), "align_read")
    wire(pins(decoder, "read_sel"), pins(read, "sel"), "read_select")
    wire(pins(decoder, "byte_we"), pins(ram, "byte_we"), "write_byte")

    ram_addr = pins(ram, "addr")
    rom_addr = []
    if rodata:
        module = build_dense_binary_rom(rodata, 32)
        lo, hi = module.bounds()
        rom = m.place(
            module, at=(ram_hi.x - 1 - hi.z, ram_hi.y + 5 - lo.y, 5 - lo.x),
            rot_cw=1, mirror_z=True, name="rodata",
        )
        wire(pins(rom, "data"), pins(read, "c"), "rodata_read")
        rom_addr = pins(rom, "addr")

    ins: list[MacroPin] = []
    outs: list[MacroPin] = []

    def expose(name: str, bus: list[MacroPin], direction: PortDirection) -> None:
        m.add_bus(name, [pin.pos for pin in bus], direction, signal_dirs=[pin.signal_dir for pin in bus])
        (ins if direction is PortDirection.INPUT else outs).extend(bus)

    def route_input(name: str, targets: list[list[MacroPin]], at: Vec3) -> None:
        panel = []
        for i, sinks in enumerate(targets):
            pos = at.offset(Direction.EAST, 2 * i)
            net = f"{name}_{i}"
            m.set_block(pos.down(), Block.glass())
            m.set_block(pos, Block.repeater(Direction.SOUTH), net=net)
            pin = MacroPin(pos, Direction.SOUTH, net)
            panel.append(pin)
            nets.append(MacroNet(net, pin, sinks))
        expose(name, panel, PortDirection.INPUT)

    route_input("addr", [
        [bus[i] for bus in (ram_addr, rom_addr) if i < len(bus)]
        for i in range(max(len(ram_addr), len(rom_addr)))
    ], Vec3(82, 1, -48))
    align = pins(load, "ctrl")
    route_input("byte_offset", [
        [dec, align[i]] for i, dec in enumerate(pins(decoder, "byte_offset"))
    ], Vec3(108, 1, -55))
    dec_size, store_size = pins(decoder, "funct3_lo"), pins(store, "funct3_lo")
    route_input("funct3", [
        [sink, dec_size[i], store_size[i]] if i < 2 else [sink]
        for i, sink in enumerate(align[2:])
    ], Vec3(100, 1, -55))
    expose("addr_hi", pins(decoder, "addr_hi"), PortDirection.INPUT)
    expose("store_data", pins(store, "rs2"), PortDirection.INPUT)
    expose("data", pins(load, "data"), PortDirection.OUTPUT)
    for instance, name, group, direction in (
        (ram, "clk", ins, PortDirection.INPUT),
        (decoder, "store_enable", ins, PortDirection.INPUT),
        (decoder, "io_we", outs, PortDirection.OUTPUT),
        (decoder, "halt_set", outs, PortDirection.OUTPUT),
    ):
        pin = MacroPin.from_port(instance, name, m)
        m.add_port(name, pin.pos, direction, signal_dir=pin.signal_dir)
        group.append(pin)
    flow = run_macro_flow(
        m,
        nets,
        keepout=io_keepout(
            input_pins=[(pin.pos, pin.signal_dir) for pin in ins],
            output_pins=[(pin.pos, pin.signal_dir) for pin in outs],
        ),
        config=MacroFlowConfig.fast(
            margin_schedule=((3, 3, 3, 3), (5, 4, 5, 3)), max_iters=85, max_expansions=210_000,
        ),
    )
    if not flow.success:
        raise RuntimeError(f"RV32I dense memory-map routing failed: {flow}")
    return flow.module


__all__ = ["build_rv32i_dense_memory_map"]
