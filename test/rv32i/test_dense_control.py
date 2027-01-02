"""Unit tests for the dense 3D RV32I instruction control unit."""

from __future__ import annotations

import unittest

from circuits.rv32i.hw.dense_control import build_rv32i_dense_control
from rsceda.hdl.abutment import measure_occupancy
from rsceda.hdl.harness import CircuitHarness


def _expected_dense_control(
    op5: int, f3: int, i30: int, z: int, r0: int, rst: int, hin: int, mem_h: int
) -> dict[str, int]:
    is_load = op5 == 0
    is_opi = op5 == 4
    is_auipc = op5 == 5
    is_st = op5 == 8
    is_op = op5 == 12
    is_lui = op5 == 13
    is_br = op5 == 24
    is_jalr = op5 == 25
    is_jal = op5 == 27
    is_sys = op5 == 28

    stop_wr = bool(rst or hin)
    rf_we = int((is_load or is_opi or is_auipc or is_op or is_lui or is_jalr or is_jal) and not stop_wr)
    store_enable = int(is_st and not stop_wr)
    halt_set = int((is_sys or bool(mem_h)) and not rst)
    pc_we = int(not (hin or halt_set))

    alu_a_sel = 1 if is_auipc else (2 if is_lui else 0)
    alu_b_sel = int(is_load or is_opi or is_auipc or is_st or is_lui or is_jalr)
    wb_sel = 1 if is_load else (2 if (is_jal or is_jalr) else 0)
    imm_fmt = 1 if is_st else (2 if is_br else (3 if (is_lui or is_auipc) else (4 if is_jal else 0)))

    if is_op:
        alu_op = (i30 << 3) | f3
    elif is_opi:
        alu_op = ((i30 if f3 == 5 else 0) << 3) | f3
    elif is_br:
        alu_op = 8 if f3 in (0, 1) else (2 if f3 in (4, 5) else (3 if f3 in (6, 7) else 0))
    else:
        alu_op = 0

    br_ok = (
        (f3 == 0 and z)
        or (f3 == 1 and not z)
        or (f3 in (4, 6) and r0)
        or (f3 in (5, 7) and not r0)
    )
    npc_sel = (2 if is_jalr else 0) | (1 if (is_jal or (is_br and br_ok)) else 0)
    return {
        "rf_we": rf_we,
        "store_enable": store_enable,
        "pc_we": pc_we,
        "halt_set": halt_set,
        "alu_b_sel": alu_b_sel,
        "alu_a_sel": alu_a_sel,
        "wb_sel": wb_sel,
        "imm_fmt": imm_fmt,
        "alu_op": alu_op,
        "next_pc_sel": npc_sel,
    }


class TestRv32iDenseControl(unittest.TestCase):
    def test_dense_control_all_opcodes_branches_halt_and_crosstalk(self) -> None:
        mod = build_rv32i_dense_control()
        occ = measure_occupancy(mod)
        self.assertLess(occ.volume, 180_000)

        tb = CircuitHarness.for_module(mod, validate=True, verify_crosstalk=True)
        vecs = []
        try:
            for op5 in (0, 3, 4, 5, 8, 12, 13, 24, 25, 27, 28):
                for f3 in (0, 1, 2, 4, 5, 6, 7) if op5 in (4, 12, 24) else (0, 2):
                    for i30 in (0, 1) if op5 in (4, 12) else (0,):
                        for z, r0 in ((0, 0), (1, 0), (0, 1)) if op5 == 24 else ((0, 0),):
                            for rst, hin, mh in (
                                ((0, 0, 0), (0, 0, 1), (1, 0, 1), (0, 1, 0))
                                if op5 in (8, 12, 28)
                                else ((0, 0, 0),)
                            ):
                                vecs.append(
                                    (
                                        {
                                            "opcode5": op5,
                                            "funct3": f3,
                                            "inst30": i30,
                                            "alu_zero": z,
                                            "alu_res0": r0,
                                            "rst": rst,
                                            "halted_in": hin,
                                            "mem_halt_set": mh,
                                        },
                                        _expected_dense_control(op5, f3, i30, z, r0, rst, hin, mh),
                                    )
                                )
            tb.verify_vectors(vecs, max_gt=400)
        finally:
            tb.sim.close()


if __name__ == "__main__":
    unittest.main()
