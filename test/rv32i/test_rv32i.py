"""Software unit and end-to-end tests for the 32-bit 3D Redstone RV32I CPU."""

from __future__ import annotations

import tempfile
import unittest

from circuits.lib.arithmetic import AluOp, build_dense_alu
from circuits.rv32i import (
    IMM_FMT_B,
    IMM_FMT_I,
    IMM_FMT_J,
    IMM_FMT_S,
    IMM_FMT_U,
    TEXT_BASE,
    Rv32iReferenceModel,
    Rv32iRunner,
    align_load_word,
    build_rv32i_control,
    build_rv32i_dense_memory,
    build_rv32i_immgen,
    build_rv32i_load_align,
    build_rv32i_store_align,
    compile_asm_to_elf,
    compile_c_to_elf,
    decode_rv32i,
    run_elf_on_qemu,
)
from circuits.rv32i.sw.isa import eval_alu32
from rsceda import CircuitHarness
from rsceda.hdl.abutment import measure_occupancy
from rsceda.sim.types import BlockType


def _expected_rv32i_control(
    op5: int,
    f3: int,
    i30: int,
    z: int,
    r0: int,
    a_hi: int,
    bmk: int,
    rst: int,
    halted_in: int,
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

    a31 = (a_hi >> 0) & 1
    a28 = (a_hi >> 1) & 1
    a20 = (a_hi >> 2) & 1
    a16 = (a_hi >> 3) & 1
    a15 = (a_hi >> 4) & 1
    is_ram = bool(a31 and a16)
    is_ro = bool(a31 and not a16 and a15)
    is_uart = bool((not a31) and a28)
    is_fin = bool((not a31) and (not a28) and a20)

    stop_wr = bool(rst or halted_in)
    rf_we = int(
        (is_load or is_opi or is_auipc or is_op or is_lui or is_jalr or is_jal) and not stop_wr
    )
    io_we = int(is_st and is_uart and not stop_wr)
    halt_set = int((is_sys or (is_st and is_fin)) and not rst)
    pc_we = int(not (halted_in or halt_set))

    bo = bmk & 3
    f3_lo = (bmk >> 2) & 3
    raw_bm = (
        (1 << bo)
        if f3_lo == 0
        else ((0b1100 if (bo & 2) else 0b0011) if f3_lo == 1 else 0b1111)
    )
    bank_we = raw_bm if (is_st and is_ram and not stop_wr) else 0

    alu_a_sel = 1 if is_auipc else (2 if is_lui else 0)
    alu_b_sel = int(is_load or is_opi or is_auipc or is_st or is_lui or is_jalr)
    wb_sel = 1 if is_load else (2 if (is_jal or is_jalr) else 0)
    imm_fmt = (
        1
        if is_st
        else (2 if is_br else (3 if (is_lui or is_auipc) else (4 if is_jal else 0)))
    )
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
        "pc_we": pc_we,
        "halt_set": halt_set,
        "io_we": io_we,
        "rodata_sel": int(is_ro),
        "alu_b_sel": alu_b_sel,
        "bank_we": bank_we,
        "alu_a_sel": alu_a_sel,
        "wb_sel": wb_sel,
        "imm_fmt": imm_fmt,
        "alu_op": alu_op,
        "next_pc_sel": npc_sel,
    }


class TestRv32iToolchainAndModel(unittest.TestCase):
    def test_clang_c_programs_match_qemu_on_reference_model(self) -> None:
        programs = {
            "fib": """
#include "redstone_rv32i.h"
static int fib(int n) {
    int a = 0, b = 1;
    for (int i = 0; i < n; i++) {
        int t = a + b;
        a = b;
        b = t;
    }
    return a;
}
int main(void) {
    volatile int n = 10;
    uart_puthex32((uint32_t)fib(n));
    return 0;
}
""",
            "recursion_gcd_mul": """
#include "redstone_rv32i.h"
__attribute__((noinline))
static int fib_rec(int n) {
    if (n <= 1) return n;
    return fib_rec(n - 1) + fib_rec(n - 2);
}
__attribute__((noinline))
static int gcd(int a, int b) {
    while (b != 0) {
        if (a > b) a -= b;
        else b -= a;
    }
    return a;
}
int main(void) {
    volatile int a = 48, b = 18, k = 6;
    uart_puthex32((uint32_t)(gcd(a, b) * fib_rec(k)));
    return 0;
}
""",
            "bytes_halfwords_strings": """
#include "redstone_rv32i.h"
int main(void) {
    uart_puts("MC!");
    volatile int8_t sb[4] = {-5, 10, -3, 12};
    volatile uint16_t uh[2] = {0x1234, 0x0010};
    int acc = 0;
    for (int i = 0; i < 4; i++) acc += sb[i];
    acc += (int)uh[0] + (int)uh[1];
    uart_puthex32((uint32_t)acc);
    return 0;
}
""",
        }
        with tempfile.TemporaryDirectory() as td:
            for name, src in programs.items():
                with self.subTest(program=name):
                    elf_path, img = compile_c_to_elf(src, f"{td}/{name}", ram_bytes=256)
                    qemu_out = run_elf_on_qemu(elf_path)
                    ref = Rv32iReferenceModel(
                        list(img.text_words), list(img.rodata_words), ram_words=64
                    )
                    ref.run(max_cycles=2_000)
                    self.assertTrue(ref.halted)
                    self.assertEqual(bytes(ref.uart_bytes), qemu_out)

    def test_asm_ebreak_and_auipc_on_reference_model(self) -> None:
        asm = """
        .section .text.start,"ax",@progbits
        .globl _start
        _start:
            auipc t0, 0
            li t1, 0x10000000
            sw t0, 0(t1)
            ebreak
        """
        with tempfile.TemporaryDirectory() as td:
            _, img = compile_asm_to_elf(asm, td)
            ref = Rv32iReferenceModel(list(img.text_words), ram_words=16)
            ref.run(max_cycles=20)
            self.assertTrue(ref.halted)
            self.assertEqual(ref.io_history, [TEXT_BASE])


class TestRv32iHardwareSubmodules(unittest.TestCase):
    def test_dense_memory_store_and_load_alignment(self) -> None:
        tb = CircuitHarness.for_module(build_rv32i_dense_memory(), validate=True, verify_crosstalk=True)
        transactions = (
            (0, 0, 2, 0xDB8123FD),
            (0, 1, 0, 0x7189),
            (0, 2, 1, 0x88017890),
            (17, 0, 2, 0x5573DFFC),
            (31, 0, 2, 0xAAAAEEFF),
            (17, 0, 1, 0xA9FF3410),
            (31, 3, 0, 0xBB),
        )
        stored: dict[int, int] = {}
        try:
            for address, offset, size, value in transactions:
                byte_count = 1 << size
                byte_we = ((1 << byte_count) - 1) << offset
                bit_mask = ((1 << (8 * byte_count)) - 1) << (8 * offset)
                stored[address] = (stored.get(address, 0) & ~bit_mask) | ((value << (8 * offset)) & bit_mask)
                for name, signal in (
                    ("addr", address), ("store_data", value), ("store_size", size), ("byte_we", byte_we),
                ):
                    tb.write(name, signal)
                tb.run_until_stable(max_gt=1200)
                for clock in (1, 0):
                    tb.write("clk", clock)
                    tb.run_until_stable(max_gt=1200)
                tb.write("byte_we", 0)
                vectors = []
                for fmt in (0, 1, 2, 4, 5):
                    offsets = (0,) if fmt == 2 else (0, 2) if fmt in (1, 5) else range(4)
                    for i in offsets:
                        vectors.append((
                            {"addr": address, "load_ctrl": (fmt << 2) | i},
                            {"data": align_load_word(stored[address], i, fmt)},
                        ))
                tb.verify_vectors(vectors, max_gt=1200)
            tb.verify_vectors([
                ({"addr": address, "load_ctrl": 2 << 2}, {"data": value}) for address, value in stored.items()
            ], max_gt=1200)
        finally:
            tb.sim.close()

    def test_dense_alu32_operations_and_open_result_pins(self) -> None:
        mod = build_dense_alu(32)
        self.assertLess(measure_occupancy(mod).volume, 807_850)
        result = mod.buses["result"]
        for i, pos in enumerate(result.positions):
            facing = result.bit_signal_dir(i)
            self.assertIsNotNone(facing)
            self.assertIs(mod.get_block(pos).facing, facing)
            self.assertIs(mod.get_block(pos.offset(facing)).kind, BlockType.AIR)
        tb = CircuitHarness.for_module(mod, validate=True, verify_crosstalk=True)
        values = (0, 1, 0x7FFFFFFF, 0x80000000, 0x80000001, 0x55555555, 0xAAAAAAAA, 0xFFFFFFFF)
        try:
            tb.verify_vectors([
                ({"a": 0x7FFFFFFF, "b": 1, "op": AluOp.SRA}, {"result": 0x3FFFFFFF, "zero": 0}),
                ({"a": 0x80000000, "b": 1, "op": AluOp.ADD}, {"result": 0x80000001, "zero": 0}),
                ({"a": 0x00FFFFFF, "b": 1, "op": AluOp.ADD}, {"result": 0x01000000, "zero": 0}),
            ], max_gt=1600)
            for op in AluOp:
                amounts = range(32) if op in (AluOp.SLL, AluOp.SRL, AluOp.SRA) else values
                vectors = []
                for a in values:
                    for b in amounts:
                        expected, zero = eval_alu32(a, b, int(op))
                        vectors.append(({"a": a, "b": b, "op": int(op)}, {"result": expected, "zero": int(zero)}))
                tb.verify_vectors(vectors, max_gt=1600)
        finally:
            tb.sim.close()

    def test_immgen_all_five_formats_and_crosstalk(self) -> None:
        tb = CircuitHarness.for_module(build_rv32i_immgen(), verify_crosstalk=True)
        words = [0x00000000, 0xFFFFFFFF, 0xDEADBEEF, 0x80100113, 0xFE0516E3, 0x7FF000EF]
        vecs = []
        for w in words:
            d = decode_rv32i(w)
            hi25 = (w >> 7) & 0x1FFFFFF
            for fmt, exp in (
                (IMM_FMT_I, d.imm_i),
                (IMM_FMT_S, d.imm_s),
                (IMM_FMT_B, d.imm_b),
                (IMM_FMT_U, d.imm_u),
                (IMM_FMT_J, d.imm_j),
            ):
                vecs.append(({"inst_hi": hi25, "imm_fmt": fmt}, {"imm": exp}))
        tb.verify_vectors(vecs, max_gt=500)

    def test_store_align_and_load_align_with_crosstalk(self) -> None:
        tb_sa = CircuitHarness.for_module(build_rv32i_store_align(), verify_crosstalk=True)
        vecs_sa = []
        for val in (0x12345678, 0xDEADBEEF, 0x00FF00AA):
            b0, b1, b2, b3 = val & 0xFF, (val >> 8) & 0xFF, (val >> 16) & 0xFF, (val >> 24) & 0xFF
            vecs_sa.append(({"rs2": val, "funct3_lo": 0}, {"bank0": b0, "bank1": b0, "bank2": b0, "bank3": b0}))
            vecs_sa.append(({"rs2": val, "funct3_lo": 1}, {"bank0": b0, "bank1": b1, "bank2": b0, "bank3": b1}))
            vecs_sa.append(({"rs2": val, "funct3_lo": 2}, {"bank0": b0, "bank1": b1, "bank2": b2, "bank3": b3}))
        tb_sa.verify_vectors(vecs_sa, max_gt=500)

        tb_la = CircuitHarness.for_module(build_rv32i_load_align(), verify_crosstalk=True)
        vecs_la = []
        for raw in (0x8172F304, 0x018273F4, 0xDEADBEEF):
            for f3 in (0, 1, 2, 4, 5):
                bos = (0,) if f3 == 2 else ((0, 2) if f3 in (1, 5) else (0, 1, 2, 3))
                for bo in bos:
                    vecs_la.append(
                        ({"raw": raw, "ctrl": (f3 << 2) | bo}, {"data": align_load_word(raw, bo, f3)})
                    )
        tb_la.verify_vectors(vecs_la, max_gt=500)

    def test_control_unit_all_opcodes_mmio_and_crosstalk(self) -> None:
        tb = CircuitHarness.for_module(build_rv32i_control(), verify_crosstalk=True)
        vecs = []
        for op5 in (0, 3, 4, 5, 8, 12, 13, 24, 25, 27, 28):
            for f3 in (0, 1, 2, 4, 5, 6, 7) if op5 in (4, 12, 24) else (0, 2):
                for i30 in (0, 1) if op5 in (4, 12) else (0,):
                    for a_hi in (0b01001, 0b10001, 0b00010, 0b00100) if op5 in (0, 8) else (0b01001,):
                        for z, r0 in ((0, 0), (1, 0), (0, 1)) if op5 == 24 else ((0, 0),):
                            for rst, hin in ((0, 0), (1, 0), (0, 1)) if op5 in (8, 12, 28) else ((0, 0),):
                                bmk = ((f3 & 3) << 2) | (1 if op5 == 8 else 0)
                                vecs.append(
                                    (
                                        {
                                            "opcode5": op5,
                                            "funct3": f3,
                                            "addr_hi": a_hi,
                                            "bmask_key": bmk,
                                            "inst30": i30,
                                            "alu_zero": z,
                                            "alu_res0": r0,
                                            "rst": rst,
                                            "halted_in": hin,
                                        },
                                        _expected_rv32i_control(op5, f3, i30, z, r0, a_hi, bmk, rst, hin),
                                    )
                                )
        tb.verify_vectors(vecs, max_gt=500)


class TestRv32iHardwareEndToEnd(unittest.TestCase):
    def test_clang_c_suite_on_3d_redstone_rv32i_matches_qemu(self) -> None:
        """Compile a real C program with Clang+LLD and verify QEMU == Golden == 3D Redstone RV32I.

        Exercises iterative Fibonacci, .rodata strings and hex lookup table, signed/unsigned
        byte and halfword memory accesses (LB/LBU/LH/LHU/SB/SH), recursive stack frames
        (SW/LW/JAL/JALR), soft-multiply (__mulsi3), MMIO UART, MMIO finisher halt, and reset.
        """
        c_source = """
#include "redstone_rv32i.h"

__attribute__((noinline))
static int fib_iter(int n) {
    int a = 0, b = 1;
    for (int i = 0; i < n; i++) {
        int t = a + b;
        a = b;
        b = t;
    }
    return a;
}

__attribute__((noinline))
static int fib_rec(int n) {
    if (n <= 1) return n;
    return fib_rec(n - 1) + fib_rec(n - 2);
}

int main(void) {
    // 1. .rodata string + UART byte stores
    uart_puts("MC!");

    // 2. Iterative loop + .rodata hex lookup (fib(10) = 55 = 0x37)
    volatile int n = 10;
    uart_puthex32((uint32_t)fib_iter(n));

    // 3. Signed int8_t (LB/SB) & unsigned uint16_t (LHU/SH) stack array
    volatile int8_t sb[4] = {-5, 10, -3, 12};
    volatile uint16_t uh[2] = {0x1234, 0x0010};
    int acc = 0;
    for (int i = 0; i < 4; i++) acc += sb[i];
    acc += (int)uh[0] + (int)uh[1];
    uart_puthex32((uint32_t)acc);

    // 4. Real recursive stack frames + __mulsi3 soft-multiply (fib_rec(5) * 6 = 30 = 0x1E)
    volatile int k = 5, m = 6;
    uart_puthex32((uint32_t)(fib_rec(k) * m));
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            elf_path, img = compile_c_to_elf(c_source, td, ram_bytes=128)
            qemu_out = run_elf_on_qemu(elf_path)
            self.assertEqual(qemu_out, b"MC!00000037\n00001252\n0000001E\n")

            runner = Rv32iRunner(img, ram_words=32, validate=True, verify_crosstalk=False)
            self.assertEqual(runner.pc, TEXT_BASE)
            res = runner.run_until_halt(max_cycles=600, verify_against_ref=True)

            self.assertTrue(res.halted)
            self.assertEqual(res.uart_bytes, qemu_out)

            # Verify HALT stays frozen on an extra clock cycle.
            runner.step_cycle(verify_against_ref=True)
            self.assertTrue(runner.halted)
            self.assertEqual(runner.pc, res.final_pc)

            # Verify synchronous reset recovers cleanly to PC = 0x80000000 and clears halted!
            runner.reset()
            self.assertEqual(runner.pc, TEXT_BASE)
            self.assertEqual(runner.io_out, 0)
            self.assertFalse(runner.halted)


if __name__ == "__main__":
    unittest.main()
