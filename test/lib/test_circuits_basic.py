"""Unit tests for primitive logic gates in ``circuits.lib.common.gates``."""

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


if __name__ == "__main__":
    unittest.main()
