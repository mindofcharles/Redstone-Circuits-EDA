"""RV32I memory datapath built around the dense, byte-masked word RAM."""

from __future__ import annotations

from circuits.lib.memory import build_dense_word_ram
from circuits.rv32i.hw.mem_align import build_rv32i_load_align, build_rv32i_store_align
from rsceda.eda.config import MacroFlowConfig
from rsceda.eda.macro_flow import run_macro_flow
from rsceda.eda.macro_router import MacroNet, MacroPin
from rsceda.hdl.keepout import io_keepout
from rsceda.hdl.module import Module, PlacedInstance


def _place_store_and_ram(m: Module, ram_words: int) -> tuple[PlacedInstance, PlacedInstance, list[MacroNet]]:
    store = m.place(build_rv32i_store_align(), name="store")
    ram = m.place(build_dense_word_ram(ram_words), at=(store.bounds()[1].x + 12, 0, 0), name="word_ram")
    outputs = [pin for byte in range(4) for pin in MacroPin.from_bus(store, f"bank{byte}", m)]
    inputs = MacroPin.from_bus(ram, "wdata", m)
    nets = [
        MacroNet(f"store_{i}", source, [sink])
        for i, (source, sink) in enumerate(zip(outputs, inputs, strict=True))
    ]
    return store, ram, nets


def build_rv32i_dense_memory(ram_words: int = 32) -> Module:
    """Connect RV32I store and load alignment to independently writable bytes.

    ``addr`` selects a word. ``store_data`` and ``store_size`` supply the
    register value and the low two store funct3 bits. The processor drives
    ``byte_we`` from its decoded store size and byte address. The ``clk``
    edge writes the enabled bytes. ``load_ctrl`` packs funct3 above the
    two low address bits and selects the aligned ``data`` output.
    """
    m = Module("rv32i_dense_memory")
    store, ram, nets = _place_store_and_ram(m, ram_words)
    load = m.place(build_rv32i_load_align(), at=(ram.bounds()[1].x + 8, 0, 0), name="load")

    def pins(instance: PlacedInstance, name: str) -> list[MacroPin]:
        return MacroPin.from_bus(instance, name, m)

    nets.extend(
        MacroNet(f"load_{i}", source, [sink])
        for i, (source, sink) in enumerate(zip(pins(ram, "rdata"), pins(load, "raw"), strict=True))
    )

    inputs = (
        (store, "rs2", "store_data"), (store, "funct3_lo", "store_size"),
        (ram, "addr", "addr"), (ram, "byte_we", "byte_we"), (load, "ctrl", "load_ctrl"),
    )
    clock = MacroPin.from_port(ram, "clk", m)
    input_pins = [p for instance, name, _ in inputs for p in pins(instance, name)]
    keepout = io_keepout(
        input_pins=[(p.pos, p.signal_dir) for p in (*input_pins, clock)],
        output_pins=[(p.pos, p.signal_dir) for p in pins(load, "data")],
    )
    flow = run_macro_flow(
        m, nets, keepout=keepout,
        config=MacroFlowConfig.fixed_margin(3, 3, 3, margin_y_bottom=3, max_iters=45, max_expansions=195_000),
    )
    if not flow.success:
        raise RuntimeError(f"RV32I dense memory routing failed: {flow}")

    m = flow.module
    for instance, name, alias in (*inputs, (load, "data", "data")):
        bus = instance.bus(name)
        m.add_bus(alias, bus.positions, bus.direction, signal_dir=bus.signal_dir, signal_dirs=bus.signal_dirs)
    terminal = ram.port("clk")
    m.add_port("clk", terminal.pos, terminal.direction, signal_dir=terminal.signal_dir)
    return m


__all__ = ["build_rv32i_dense_memory"]
