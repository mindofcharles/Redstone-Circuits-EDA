"""Electrical checks for the paired register operand lanes."""

import unittest

from circuits.cpu8.hw.datapath_routing import place_datapath_alu
from circuits.cpu8.hw.operand_routing import build_operand_nets, place_operand_mux
from circuits.cpu8.hw.placement import place_normalized
from circuits.lib.arithmetic import AluOp, build_dense_alu
from circuits.lib.memory import build_dense_binary_regfile
from circuits.lib.mux import build_dense_mux
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Direction


class TestPairedOperandLanes(unittest.TestCase):
    def test_store_tap_preserves_every_byte_across_selector_codes(self) -> None:
        m = Module("operand_seam_test")
        rf = place_normalized(m, build_dense_binary_regfile(8, 8), (0, 0, 0), "rf")
        alu = place_datapath_alu(m, build_dense_alu(8, paired_inputs=True), rf, rf.bounds()[1].z + 1)
        mux = place_operand_mux(m, build_dense_mux(3, 8), rf)

        sink_mod = Module("sink")
        for name in ("wdata", "d"):
            sink_mod.add_bus(name, [(i, 0, 0) for i in range(8)], PortDirection.INPUT, signal_dir=Direction.SOUTH)
        sink = m.place(sink_mod, at=(100, 0, 0), name="sink")
        lanes = build_operand_nets(m, rf, mux, alu, sink, sink, paired=True)
        taps = [next(net.driver.pos for net in group if net.name.startswith("rd2_")) for group in lanes]
        m.add_bus("store", taps, PortDirection.OUTPUT, signal_dir=Direction.NORTH)

        ports = [(rf, name) for name in ("waddr", "wdata", "raddr1", "raddr2")]
        ports.extend(((alu, "op"), (alu, "result"), (mux, "sel")))
        for inst, name in ports:
            bus = inst.bus(name)
            m.add_bus(name, bus.positions, bus.direction, signal_dir=bus.signal_dir)
        for name in ("clk", "we"):
            port = rf.port(name)
            m.add_port(name, port.pos, port.direction, signal_dir=port.signal_dir)

        tb = CircuitHarness.for_module(m, verify_crosstalk=True)
        try:
            tb.write("raddr1", 0)
            tb.write("raddr2", 1)
            tb.write("waddr", 1)
            tb.write("we", 1)
            tb.write("op", AluOp.ADD)
            for value in range(256):
                tb.write("wdata", value)
                tb.run_until_stable(max_gt=500)
                tb.write("clk", 1)
                tb.run_until_stable(max_gt=500)
                tb.write("clk", 0)
                tb.run_until_stable(max_gt=500)
                tb.verify_vectors(
                    [
                        ({"sel": sel}, {"store": value, "result": value if sel == 0 else 0})
                        for sel in range(4)
                    ],
                    max_gt=500,
                )
        finally:
            tb.sim.close()
