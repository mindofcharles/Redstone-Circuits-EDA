"""Unit tests for primitive logic gates, multiplexers, and address decoders."""

import unittest

from circuits.lib.common.gates import (
    build_and_gate,
    build_buffer,
    build_nand_gate,
    build_nor_gate,
    build_not_gate,
    build_or_gate,
    build_xnor_gate,
    build_xor_gate,
)
from circuits.lib.legacy.mux import (
    build_bus_mux,
    build_bus_mux2,
    build_decoder,
    build_mux2,
)
from rsceda.hdl.harness import CircuitHarness


class TestBasicCircuits(unittest.TestCase):
    def test_single_input_gates(self) -> None:
        tb_buf = CircuitHarness.for_module(build_buffer(delay=2), verify_crosstalk=True)
        tb_buf.verify_vectors([({"in": 0}, {"out": 0}), ({"in": 1}, {"out": 1}), ({"in": 0}, {"out": 0})])

        tb_not = CircuitHarness.for_module(build_not_gate(), verify_crosstalk=True)
        tb_not.verify_vectors([({"in": 0}, {"out": 1}), ({"in": 1}, {"out": 0}), ({"in": 0}, {"out": 1})])

    def test_all_two_input_gates_truth_tables(self) -> None:
        specs = [
            ("OR", build_or_gate(), lambda a, b: a | b),
            ("NOR", build_nor_gate(), lambda a, b: int(not (a | b))),
            ("AND", build_and_gate(), lambda a, b: a & b),
            ("NAND", build_nand_gate(), lambda a, b: int(not (a & b))),
            ("XOR", build_xor_gate(), lambda a, b: a ^ b),
            ("XNOR", build_xnor_gate(), lambda a, b: int(not (a ^ b))),
        ]
        for label, mod, fn in specs:
            with self.subTest(gate=label):
                tb = CircuitHarness.for_module(mod, verify_crosstalk=True)
                vectors = [
                    ({"a": a, "b": b}, {"out": fn(a, b)})
                    for a in (0, 1)
                    for b in (0, 1)
                ]
                tb.verify_vectors(vectors)

                # Also verify XOR against ReferenceSimulator directly.
                if label == "XOR":
                    tb_ref = CircuitHarness.for_module(
                        mod, verify_crosstalk=True, use_reference=True
                    )
                    tb_ref.verify_vectors(vectors)

    def test_mux2_exhaustive(self) -> None:
        mod = build_mux2()
        for use_ref in (False, True):
            tb = CircuitHarness.for_module(
                mod, verify_crosstalk=True, use_reference=use_ref
            )
            vectors = [
                ({"a": a, "b": b, "sel": s}, {"out": b if s else a})
                for s in (0, 1)
                for a in (0, 1)
                for b in (0, 1)
            ]
            tb.verify_vectors(vectors)

    def test_bus_mux2_8bit_and_16bit(self) -> None:
        tb8 = CircuitHarness.for_module(build_bus_mux2(8), verify_crosstalk=True)
        tb8.verify_vectors(
            [
                ({"a": 0xAA, "b": 0x55, "sel": 0}, {"out": 0xAA}),
                ({"a": 0xAA, "b": 0x55, "sel": 1}, {"out": 0x55}),
                ({"a": 0x0F, "b": 0xF0, "sel": 0}, {"out": 0x0F}),
                ({"a": 0x0F, "b": 0xF0, "sel": 1}, {"out": 0xF0}),
                ({"a": 0x00, "b": 0xFF, "sel": 1}, {"out": 0xFF}),
            ]
        )

        tb16 = CircuitHarness.for_module(build_bus_mux2(16), verify_crosstalk=True)
        tb16.verify_vectors(
            [
                ({"a": 0xCAFE, "b": 0xBEEF, "sel": 0}, {"out": 0xCAFE}),
                ({"a": 0xCAFE, "b": 0xBEEF, "sel": 1}, {"out": 0xBEEF}),
            ]
        )

    def test_decoder_1bit_to_5bit(self) -> None:
        for bits in (1, 2, 3, 4, 5):
            with self.subTest(addr_bits=bits):
                mod = build_decoder(bits)
                tb = CircuitHarness.for_module(mod, verify_crosstalk=True)
                n = 1 << bits
                # Test every single decoded output for 1..5 bits (up to 32-way RV32I decoder!).
                vectors = [({"addr": i}, {"out": 1 << i}) for i in range(n)]
                tb.verify_vectors(vectors)

        # Spot-check 3-bit decoder against ReferenceSimulator.
        tb_ref = CircuitHarness.for_module(
            build_decoder(3), verify_crosstalk=True, use_reference=True
        )
        tb_ref.verify_vectors([({"addr": i}, {"out": 1 << i}) for i in range(8)])

    def test_bus_mux_4to1_and_8to1(self) -> None:
        tb4 = CircuitHarness.for_module(
            build_bus_mux(width=4, num_inputs=4), verify_crosstalk=True
        )
        vals4 = {"in0": 0x3, "in1": 0xA, "in2": 0x5, "in3": 0xF}
        tb4.verify_vectors(
            [({**vals4, "sel": i}, {"out": vals4[f"in{i}"]}) for i in range(4)]
        )

        tb8 = CircuitHarness.for_module(
            build_bus_mux(width=8, num_inputs=8), verify_crosstalk=True
        )
        vals8 = {
            "in0": 0x11,
            "in1": 0x22,
            "in2": 0x33,
            "in3": 0x44,
            "in4": 0x55,
            "in5": 0x66,
            "in6": 0x77,
            "in7": 0x88,
        }
        tb8.verify_vectors(
            [({**vals8, "sel": i}, {"out": vals8[f"in{i}"]}) for i in range(8)]
        )

    def test_bus_mux3_and_bus_mux4(self) -> None:
        from circuits.lib.legacy import build_bus_mux3, build_bus_mux4

        tb3 = CircuitHarness.for_module(build_bus_mux3(8), verify_crosstalk=True)
        tb3.verify_vectors(
            [
                ({"a": 0x12, "b": 0x34, "c": 0x56, "sel0": 0, "sel1": 0}, {"out": 0x12}),
                ({"a": 0x12, "b": 0x34, "c": 0x56, "sel0": 1, "sel1": 0}, {"out": 0x34}),
                ({"a": 0x12, "b": 0x34, "c": 0x56, "sel0": 0, "sel1": 1}, {"out": 0x56}),
                ({"a": 0x12, "b": 0x34, "c": 0x56, "sel0": 1, "sel1": 1}, {"out": 0x56}),
            ]
        )

        tb4 = CircuitHarness.for_module(build_bus_mux4(8), verify_crosstalk=True)
        tb4.verify_vectors(
            [
                ({"a": 0xA1, "b": 0xB2, "c": 0xC3, "d": 0xD4, "sel0": 0, "sel1": 0}, {"out": 0xA1}),
                ({"a": 0xA1, "b": 0xB2, "c": 0xC3, "d": 0xD4, "sel0": 1, "sel1": 0}, {"out": 0xB2}),
                ({"a": 0xA1, "b": 0xB2, "c": 0xC3, "d": 0xD4, "sel0": 0, "sel1": 1}, {"out": 0xC3}),
                ({"a": 0xA1, "b": 0xB2, "c": 0xC3, "d": 0xD4, "sel0": 1, "sel1": 1}, {"out": 0xD4}),
            ]
        )


if __name__ == "__main__":
    unittest.main()
