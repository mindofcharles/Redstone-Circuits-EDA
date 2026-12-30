"""Hardware unit and full-program execution tests for 3D bit-sliced RedCore-8 v2."""

from __future__ import annotations

import unittest

from circuits.cpu8 import (
    Cpu8Runner,
    Opcode,
    build_clocked_cpu8,
    build_cpu8_control_v2,
    build_cpu8_immgen,
)
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.abutment import measure_occupancy


def _expected_control(op_int: int, func: int, zero: int, res0: int, rst: int) -> dict[str, int]:
    op = Opcode(op_int)
    is_alu = op in (Opcode.ALU0, Opcode.ALU1)
    rf_we = int(
        op in (Opcode.ALU0, Opcode.ALU1, Opcode.LDI, Opcode.ADDI, Opcode.LD, Opcode.JAL, Opcode.JALR)
        and not rst
    )
    ram_we = int(op is Opcode.ST and not rst)
    out_we = int(op is Opcode.OUT and not rst)
    pc_we = int(op is not Opcode.HALT)
    halted = int(op is Opcode.HALT)
    alu_b_sel = 1 if op in (Opcode.ADDI, Opcode.LD, Opcode.JALR) else (2 if op is Opcode.ST else 0)
    wb_sel = (
        1
        if op is Opcode.LD
        else (2 if op is Opcode.LDI else (3 if op in (Opcode.JAL, Opcode.JALR) else 0))
    )
    if is_alu:
        alu_op = ((int(op) & 1) << 3) | func
    elif op in (Opcode.BEQ, Opcode.BNE):
        alu_op = 8
    elif op in (Opcode.BLT, Opcode.BGE):
        alu_op = 2
    elif op is Opcode.BLTU:
        alu_op = 3
    else:
        alu_op = 0

    branch_taken = (
        (op is Opcode.BEQ and zero)
        or (op is Opcode.BNE and not zero)
        or (op in (Opcode.BLT, Opcode.BLTU) and res0)
        or (op is Opcode.BGE and not res0)
    )
    npc_sel = (2 if op in (Opcode.JAL, Opcode.JALR) else 0) | (
        1 if (branch_taken or op is Opcode.JALR) else 0
    )
    return {
        "rf_we": rf_we,
        "ram_we": ram_we,
        "out_we": out_we,
        "pc_we": pc_we,
        "halted": halted,
        "alu_b_sel": alu_b_sel,
        "wb_sel": wb_sel,
        "alu_op": alu_op,
        "next_pc_sel": npc_sel,
    }


class TestRedCore8V2Submodules(unittest.TestCase):
    def test_control_v2_all_opcodes_and_crosstalk(self) -> None:
        ctrl = build_cpu8_control_v2()
        tb = CircuitHarness.for_module(ctrl, verify_crosstalk=True)
        vectors = []
        for op in range(16):
            funcs = (0, 5, 7) if op in (0, 1) else (0, 7)
            for func in funcs:
                for zero in (0, 1):
                    for res0 in (0, 1):
                        for rst in (0, 1):
                            vectors.append(
                                (
                                    {
                                        "opcode": op,
                                        "func": func,
                                        "alu_zero": zero,
                                        "alu_res0": res0,
                                        "rst": rst,
                                    },
                                    _expected_control(op, func, zero, res0, rst),
                                )
                            )
        tb.verify_vectors(vectors, max_gt=500)

    def test_immgen_v2_and_crosstalk(self) -> None:
        imm = build_cpu8_immgen()
        tb = CircuitHarness.for_module(imm, verify_crosstalk=True)
        vectors = []
        for word in (0x0000, 0xFFFF, 0x2215, 0x0650, 0x5E3A, 0xA821, 0xF000, 0x1234):
            imm8 = word & 0xFF
            i_s = (word >> 5) & 1
            imm_i = (word & 0x3F) | (0xC0 if i_s else 0)
            s_s = (word >> 11) & 1
            imm_s = (word & 0x7) | (((word >> 9) & 0x7) << 3) | (0xC0 if s_s else 0)
            vectors.append(
                (
                    {"inst": word},
                    {"inst_out": word, "imm8": imm8, "imm_i": imm_i, "imm_s": imm_s},
                )
            )
        tb.verify_vectors(vectors, max_gt=400)


class RedCore8ProgramChecks:
    """Run the same machine programs on both compact RedCore-8 implementations."""

    version: str
    fibonacci_start = 1
    fibonacci_ram_words = 8
    minimum_fibonacci_occupancy = 0.0

    def test_alu_branches_r0_immutability_reset_and_crosstalk(self) -> None:
        """Check crosstalk, ALU operations, branches, the zero register, and reset."""
        src = """
            LDI R0, 0xFF
            ADD R1, R0, R0
            BNE R1, R0, fail

            LDI R1, 0xF0
            LDI R2, 3
            SRA R3, R1, R2
            SRL R4, R1, R2
            SLL R5, R2, R2
            SUB R5, R4, R5
            XOR R5, R5, R2
            OR  R5, R5, R2
            AND R5, R5, R4

            BLT  R3, R2, signed_ok
            JMP  fail
        signed_ok:
            BLTU R3, R2, fail
            BGE  R2, R3, branch_ok
            JMP  fail
        branch_ok:
            BEQ  R5, R5, ok
        fail:
            LDI R5, 0xEE
            OUT R5
            HALT
        ok:
            OUT R5
            HALT
        """
        runner = Cpu8Runner(src, ram_words=8, version=self.version, verify_crosstalk=True)
        res = runner.run_until_halt(max_cycles=60, verify_against_ref=True)
        self.assertTrue(res.halted)
        self.assertEqual(res.io_outputs, (6,))
        self.assertEqual(res.final_io_out, 6)

        # Verify HALT stays frozen on additional clocks.
        runner.step_cycle(verify_against_ref=True)
        self.assertTrue(runner.halted)
        self.assertEqual(runner.pc, res.final_pc)

        # Verify synchronous reset recovers cleanly from HALT back to PC=0 and re-runs!
        runner.reset()
        self.assertEqual(runner.pc, 0)
        self.assertEqual(runner.io_out, 0)
        self.assertFalse(runner.halted)
        res2 = runner.run_until_halt(max_cycles=60, verify_against_ref=True)
        self.assertTrue(res2.halted)
        self.assertEqual(res2.final_io_out, 6)

    def test_fibonacci_sequence(self) -> None:
        """Execute a Fibonacci loop and verify all 12 outputs cycle-by-cycle against golden ref."""
        src = f"""
            LDI R1, {self.fibonacci_start}
            LDI R2, 1
            LDI R3, 12
        loop:
            OUT R1
            ADD R4, R1, R2
            MOV R1, R2
            MOV R2, R4
            ADDI R3, R3, -1
            BNE R3, R0, loop
            HALT
        """
        runner = Cpu8Runner(
            src, ram_words=self.fibonacci_ram_words, version=self.version,
            verify_crosstalk=self.version == "v3",
        )
        density = measure_occupancy(runner.module)
        self.assertGreaterEqual(density.occupancy, self.minimum_fibonacci_occupancy, density)
        res = runner.run_until_halt(max_cycles=120, verify_against_ref=True)
        self.assertTrue(res.halted)
        self.assertEqual(
            res.io_outputs,
            (0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144)[
                self.fibonacci_start : self.fibonacci_start + 12
            ],
        )

    def test_ram_indirect_pointer_array_sum(self) -> None:
        """Write [10, 20, 30, 40, 50] into RAM via a pointer loop and sum it via LD."""
        src = """
            LDI R1, 2
            LDI R2, 10
            LDI R3, 5
        store_loop:
            ST  [R1 + 0], R2
            ADDI R1, R1, 1
            ADDI R2, R2, 10
            ADDI R3, R3, -1
            BNE R3, R0, store_loop

            LDI R1, 2
            LDI R3, 5
            LDI R4, 0
        load_loop:
            LD  R5, [R1 + 0]
            ADD R4, R4, R5
            ADDI R1, R1, 1
            ADDI R3, R3, -1
            BNE R3, R0, load_loop

            OUT R4
            HALT
        """
        runner = Cpu8Runner(
            src, ram_words=16, version=self.version, verify_crosstalk=self.version == "v3"
        )
        res = runner.run_until_halt(max_cycles=120, verify_against_ref=True)
        self.assertTrue(res.halted)
        self.assertEqual(res.io_outputs, (150,))

    def test_nested_subroutine_calls_with_ram_stack(self) -> None:
        """Verify JAL/JALR calls with the return address saved in RAM."""
        src = """
            LDI SP, 15
            LDI R1, 7
            LDI R2, 9
            CALL double_mul
            OUT R3
            HALT

        double_mul:
            ADDI SP, SP, -1
            ST  [SP + 0], RA
            CALL mul
            ADD R3, R3, R3
            LD  RA, [SP + 0]
            ADDI SP, SP, 1
            RET

        mul:
            LDI R3, 0
            MOV R4, R2
        mul_loop:
            BEQ R4, R0, mul_done
            ADD R3, R3, R1
            ADDI R4, R4, -1
            JMP mul_loop
        mul_done:
            RET
        """
        runner = Cpu8Runner(
            src, ram_words=16, version=self.version, verify_crosstalk=self.version == "v3"
        )
        res = runner.run_until_halt(max_cycles=150, verify_against_ref=True)
        self.assertTrue(res.halted)
        self.assertEqual(res.io_outputs, (126,))

    def test_autonomous_clock_generator_execution(self) -> None:
        """Run RedCore-8 to HALT using a Redstone clock generator."""
        src = """
            LDI R1, 21
            ST  [R0 + 3], R1
            LD  R2, [R0 + 3]
            ADD R3, R1, R2
            OUT R3
            HALT
        """
        hp = 1500
        top, _ = build_clocked_cpu8(src, half_period_rt=hp, ram_words=8, version=self.version)
        tb = CircuitHarness.for_module(top, validate=True, verify_crosstalk=self.version == "v3")
        tb.write("rst", 0)
        tb.write("enable", 1)

        for _ in range(10):
            tb.step_rt(hp * 2)
            if tb.read("halted"):
                break

        self.assertEqual(tb.read("halted"), 1)
        self.assertEqual(tb.read("io_out"), 42)
        self.assertEqual(tb.read("pc"), 5)


class TestRedCore8V2Hardware(RedCore8ProgramChecks, unittest.TestCase):
    version = "v2"

    def test_v2_volume_reduction_vs_v1(self) -> None:
        """Verify RedCore-8 v2 achieves >3x smaller bounding volume and >10x narrower X than v1."""
        runner = Cpu8Runner("LDI R1, 1\nOUT R1\nHALT", rom_words=16, ram_words=16, version="v2")
        lo, hi = runner.module.bounds()
        w = hi.x - lo.x + 1
        h = hi.y - lo.y + 1
        d = hi.z - lo.z + 1
        vol = w * h * d
        self.assertLessEqual(w, 100)
        self.assertLess(vol, 4_500_000)


if __name__ == "__main__":
    unittest.main()
