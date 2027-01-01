"""Software unit tests for RedCore-8 ISA, assembler, control unit, and 3D Redstone CPU."""

from __future__ import annotations

import unittest

from circuits.cpu8 import (
    AssemblyError,
    Cpu8ReferenceModel,
    Cpu8Runner,
    Opcode,
    assemble,
    build_clocked_cpu8,
    build_cpu8_control,
    decode_inst,
    disassemble,
)
from circuits.cpu8.hw.writeback import build_latched_writeback_mux, place_writeback_return
from circuits.cpu8.hw.writeback_link import place_writeback_link
from circuits.lib.memory import build_dense_binary_regfile
from circuits.lib.mux import build_dense_mux
from rsceda.eda.macro_router import MacroPin
from rsceda.hdl.abutment import measure_occupancy
from rsceda.hdl.harness import CircuitHarness
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction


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


class TestCpu8IsaAndAssembler(unittest.TestCase):
    def test_assemble_disassemble_and_pseudo_instructions(self) -> None:
        src = """
            ; Test all instruction forms and aliases
        start:
            NOP
            LDI R1, 0x2A
            MOV R2, R1
            ADDI R3, R2, -5
            ADD R4, R1, R3
            SUB R5, R4, R2
            SRA R5, R5, R1
            ST [SP + 2], R4
            LD R1, 2(SP)
            BEQ R1, R4, done
            BGT R1, ZERO, start
            BLE R2, R3, done
            CALL subr
            JMP done
        subr:
            OUT RA
            RET
        done:
            HALT
        """
        words = assemble(src)
        self.assertEqual(len(words), 17)
        self.assertEqual(words[0], 0x0000)  # NOP = ADD R0, R0, R0
        self.assertEqual(decode_inst(words[1]).opcode, Opcode.LDI)
        self.assertEqual(decode_inst(words[1]).imm8, 0x2A)
        self.assertEqual(decode_inst(words[3]).imm_i_s, -5)
        self.assertEqual(decode_inst(words[-1]).opcode, Opcode.HALT)

        listing = disassemble(words)
        self.assertIn("LDI R1, 42", listing)
        self.assertIn("ST [R7 + 2], R4", listing)
        self.assertIn("LD R1, [R7 + 2]", listing)
        self.assertIn("HALT", listing)

    def test_assembler_error_handling(self) -> None:
        with self.assertRaises(AssemblyError):
            assemble("LDI R8, 1")
        with self.assertRaises(AssemblyError):
            assemble("ADDI R1, R1, 40")
        with self.assertRaises(AssemblyError):
            assemble("dup:\nNOP\ndup:\nHALT")
        with self.assertRaises(AssemblyError):
            assemble("UNKNOWN R1, R2")

    def test_reference_model_recursive_sum(self) -> None:
        # Compute sum(1..6) = 21 recursively using software stack SP (R7) in RAM.
        src = """
            LDI SP, 15
            LDI R1, 6
            CALL sum_rec
            OUT R2
            HALT
        sum_rec:
            BNE R1, ZERO, rec_body
            LDI R2, 0
            RET
        rec_body:
            ADDI SP, SP, -2
            ST [SP + 0], RA
            ST [SP + 1], R1
            ADDI R1, R1, -1
            CALL sum_rec
            LD R1, [SP + 1]
            LD RA, [SP + 0]
            ADDI SP, SP, 2
            ADD R2, R2, R1
            RET
        """
        ref = Cpu8ReferenceModel(assemble(src), ram_words=16)
        ref.run(max_cycles=300)
        self.assertTrue(ref.halted)
        self.assertEqual(ref.io_history, [21])


class TestCpu8ControlUnit(unittest.TestCase):
    def test_control_unit_all_opcodes_and_crosstalk(self) -> None:
        ctrl = build_cpu8_control()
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


class TestWritebackMux(unittest.TestCase):
    def test_reordered_mux_holds_each_output_while_its_inputs_change(self) -> None:
        mux = build_dense_mux(4, 8, input_order=(0, 2, 1, 3))
        self.assertGreater(mux.buses["b"].bit(0).y, mux.buses["c"].bit(0).y)
        latched = build_latched_writeback_mux(mux)
        assert latched is not None
        tb = CircuitHarness.for_module(latched, validate=True, verify_crosstalk=True)
        try:
            tb.verify_vectors(
                [
                    ({"lock": 0, "sel": 0, "a": 0x81, "b": 0x2A, "c": 0xA5, "d": 0x7E}, {"y": 0x81}),
                    ({"sel": 1}, {"y": 0x2A}),
                    ({"lock": 1}, {"y": 0x2A}),
                    ({"sel": 2, "b": 0xD5}, {"y": 0x2A}),
                    ({"lock": 0}, {"y": 0xA5}),
                    ({"sel": 3}, {"y": 0x7E}),
                    ({"lock": 1}, {"y": 0x7E}),
                    ({"sel": 0, "a": 0xFF, "d": 0x00}, {"y": 0x7E}),
                    ({"lock": 0}, {"y": 0xFF}),
                ],
                max_gt=150,
            )
            tb.write("lock", 1)
            for _ in range(150):
                tb.step_gt(1)
                if tb.read("commit"):
                    break
            self.assertEqual(tb.read("commit"), 1)
            self.assertTrue(all(tb.sim.get_repeater_locked(p) for p in tb.buses["y"].positions))
        finally:
            tb.sim.close()

    def test_folded_register_inputs_preserve_data_and_clock(self) -> None:
        for words, width in ((8, 8), (32, 32)):
            with self.subTest(width=width):
                top = Module("writeback_test")
                rf = top.place(build_dense_binary_regfile(words, width), name="rf")
                path = place_writeback_return(top, rf, height=18)
                for name in ("waddr", "raddr1", "raddr2", "rdata1", "rdata2"):
                    bus = rf.bus(name)
                    top.add_bus(name, bus.positions, bus.direction, signal_dir=bus.signal_dir)
                data = path.bus("data")
                if width == 8:
                    entries = MacroPin.from_bus(path, "data", top)
                    sources = []
                    for i, entry in enumerate(entries):
                        pos = entry.pos.add((-4, 23, 2))
                        net = f"source_{i}"
                        top.set_block(pos.down(), Block.glass())
                        top.set_block(pos, Block.repeater(Direction.SOUTH), net=net)
                        sources.append(MacroPin(pos, Direction.SOUTH, net))
                    self.assertIsNotNone(place_writeback_link(top, sources, entries))
                    top.add_bus("data", [p.pos for p in sources], PortDirection.INPUT, signal_dir=Direction.SOUTH)
                else:
                    top.add_bus("data", data.positions, PortDirection.INPUT, signal_dirs=data.signal_dirs)
                for name, inst in (("clk", path), ("we", rf)):
                    port = inst.port(name)
                    top.add_port(name, port.pos, PortDirection.INPUT, signal_dir=port.signal_dir)

                h = CircuitHarness.for_module(top, validate=True, verify_crosstalk=True)
                try:
                    mask = (1 << width) - 1
                    h.write("data", mask)
                    wdata_ports = rf.bus_positions("wdata")
                    for _ in range(150):
                        h.step_gt(1)
                        received = [h.sim.get_signal_at(p) > 0 for p in wdata_ports]
                        if any(received):
                            self.assertTrue(all(received), "Writeback bits must arrive together")
                            break
                    else:
                        self.fail("Writeback data did not reach the register file")
                    values = (0x55555555 & mask, 0xAAAAAAAA & mask, mask)
                    h.write("we", 1)
                    for addr, value in zip((1, words // 2, words - 1), values):
                        h.write("waddr", addr)
                        h.write("data", value)
                        h.run_until_stable()
                        for clk in (1, 0):
                            h.write("clk", clk)
                            h.run_until_stable()
                    h.write("we", 0)
                    h.verify_vectors([
                        ({"raddr1": 1, "raddr2": words - 1}, {"rdata1": values[0], "rdata2": values[2]}),
                        ({"raddr1": words // 2, "raddr2": 1}, {"rdata1": values[1], "rdata2": values[0]}),
                        ({"raddr1": 0, "raddr2": words // 2}, {"rdata1": 0, "rdata2": values[1]}),
                    ])
                finally:
                    h.sim.close()


class TestRedCore8Hardware(unittest.TestCase):
    def test_alu_branches_r0_immutability_reset_and_crosstalk(self) -> None:
        """Full 3D CPU crosstalk check + ALU ops, signed/unsigned branches, R0=0, and reset."""
        src = """
            ; Verify R0 ignores writes
            LDI R0, 0xFF
            ADD R1, R0, R0
            BNE R1, R0, fail

            ; Arithmetic, bitwise, shifts, comparisons
            LDI R1, 0xF0        ; -16 signed, 240 unsigned
            LDI R2, 3
            SRA R3, R1, R2      ; 0xFE (-2)
            SRL R4, R1, R2      ; 0x1E (30)
            SLL R5, R2, R2      ; 24
            SUB R5, R4, R5      ; 30 - 24 = 6
            XOR R5, R5, R2      ; 6 ^ 3 = 5
            OR  R5, R5, R2      ; 5 | 3 = 7
            AND R5, R5, R4      ; 7 & 30 = 6

            ; Signed vs unsigned branch check: R3 (-2 / 254) vs R2 (+3 / 3)
            BLT  R3, R2, signed_ok
            JMP  fail
        signed_ok:
            BLTU R3, R2, fail       ; 254 < 3 is FALSE
            BGE  R2, R3, branch_ok  ; +3 >= -2 is TRUE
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
        runner = Cpu8Runner(src, ram_words=8, verify_crosstalk=True)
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

    def test_fibonacci_sequence_on_3d_redstone_cpu(self) -> None:
        """Execute a real Fibonacci loop and verify all 12 outputs cycle-by-cycle."""
        src = """
            LDI R1, 0       ; a = 0
            LDI R2, 1       ; b = 1
            LDI R3, 12      ; emit 12 Fibonacci numbers
        loop:
            OUT R1
            ADD R4, R1, R2  ; next = a + b
            MOV R1, R2
            MOV R2, R4
            ADDI R3, R3, -1
            BNE R3, R0, loop
            HALT
        """
        runner = Cpu8Runner(src, ram_words=16)
        occ = measure_occupancy(runner.module)
        self.assertLessEqual(occ.volume, 171_810)
        self.assertLess(occ.block_count, 51_647)
        self.assertEqual(runner.layout.increment_inst.module_name, "dense_incrementer_8")
        self.assertIsNotNone(runner.layout.writeback_return_inst)
        self.assertIsNotNone(runner.layout.writeback_link_inst)
        writeback = runner.layout.writeback_inst
        for source, sink in zip(runner.layout.ram_inst.bus_positions("rdata"), writeback.bus_positions("b")):
            self.assertEqual(source.offset(Direction.SOUTH, 5), sink)
        for source, sink in zip(runner.layout.rf_inst.bus_positions("rdata1"), runner.layout.alu_inst.bus_positions("a")):
            self.assertEqual(source.offset(Direction.SOUTH), sink)
        operand_mux = runner.module.instances["alub_mux3"]
        for source, sink in zip(operand_mux.bus_positions("y"), runner.layout.alu_inst.bus_positions("b"), strict=True):
            self.assertEqual(source.offset(Direction.SOUTH, 3), sink)
            for step in (1, 2):
                self.assertEqual(runner.module.get_block(source.offset(Direction.SOUTH, step)), Block.repeater(Direction.SOUTH))
        self.assertEqual(runner.pc, 0)
        res = runner.run_until_halt(max_cycles=120, verify_against_ref=True)
        self.assertTrue(res.halted)
        self.assertEqual(
            res.io_outputs,
            (0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89),
        )
        h = runner.harness
        clocks = [inst.port("clk").pos for inst in (
            runner.layout.pc_inst, runner.layout.rf_inst, runner.layout.out_inst, runner.layout.ram_inst,
        )]
        instruction_locks = [p.offset(Direction.NORTH) for p in runner.layout.instruction_inst.bus_positions("q")]
        writeback_locks = writeback.bus_positions("y")
        h.write("clk", 1)
        for _ in range(500):
            h.step_gt(1)
            if any(h.sim.get_signal_at(pos) for pos in clocks):
                self.assertTrue(all(h.sim.get_repeater_locked(p) for p in (*instruction_locks, *writeback_locks)))
                break
        else:
            self.fail("The storage clock never followed the latch clocks")
        h.sim.close()

    def test_spacious_density_profile_expands_volume_and_runs_cleanly(self) -> None:
        """Verify density='spacious' increases inter-macro clearance while executing identically."""
        src = """
            LDI R1, 9
            LDI R2, 4
            ST  [R0 + 2], R1
            LD  R3, [R0 + 2]
            SUB R4, R3, R2
            OUT R4
            HALT
        """
        dense_r = Cpu8Runner(src, ram_words=8, density="dense", verify_crosstalk=True)
        spacious_r = Cpu8Runner(src, ram_words=8, density="spacious", verify_crosstalk=True)
        self.assertLess(
            measure_occupancy(dense_r.module).volume,
            measure_occupancy(spacious_r.module).volume,
        )
        for runner in (dense_r, spacious_r):
            res = runner.run_until_halt(max_cycles=20, verify_against_ref=True)
            self.assertTrue(res.halted)
            self.assertEqual(res.io_outputs, (5,))
            runner.harness.sim.close()

    def test_ram_indirect_pointer_array_sum(self) -> None:
        """Write [10, 20, 30, 40, 50] into RAM via pointer loop, then sum back via LD."""
        src = """
            ; Store 5 elements at RAM[2..6]
            LDI R1, 2       ; ptr = 2
            LDI R2, 10      ; val = 10
            LDI R3, 5       ; count = 5
        store_loop:
            ST  [R1 + 0], R2
            ADDI R1, R1, 1
            ADDI R2, R2, 10
            ADDI R3, R3, -1
            BNE R3, R0, store_loop

            ; Sum RAM[2..6] using indirect load
            LDI R1, 2       ; ptr = 2
            LDI R3, 5       ; count = 5
            LDI R4, 0       ; sum = 0
        load_loop:
            LD  R5, [R1 + 0]
            ADD R4, R4, R5
            ADDI R1, R1, 1
            ADDI R3, R3, -1
            BNE R3, R0, load_loop

            OUT R4
            HALT
        """
        runner = Cpu8Runner(src, ram_words=16, verify_crosstalk=False)
        res = runner.run_until_halt(max_cycles=120, verify_against_ref=True)
        self.assertTrue(res.halted)
        self.assertEqual(res.io_outputs, (150,))

    def test_nested_subroutine_calls_with_ram_stack(self) -> None:
        """Verify JAL/JALR nested subroutine calls with RA saved/restored on a RAM stack."""
        # main calls double_mul(7, 9) which saves RA on SP stack, calls mul(7, 9)=63,
        # doubles it to 126, restores RA, and returns to main!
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
            ADD R3, R3, R3  ; 2 * (R1 * R2)
            LD  RA, [SP + 0]
            ADDI SP, SP, 1
            RET

        mul:
            ; R3 = R1 * R2 (loop addition)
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
        runner = Cpu8Runner(src, ram_words=16, verify_crosstalk=False)
        res = runner.run_until_halt(max_cycles=150, verify_against_ref=True)
        self.assertTrue(res.halted)
        self.assertEqual(res.io_outputs, (126,))

    def test_autonomous_clock_generator_execution(self) -> None:
        """Attach a real 3D Redstone ClockGenerator and let RedCore-8 self-clock to HALT."""
        src = """
            LDI R1, 21
            ST  [R0 + 3], R1
            LD  R2, [R0 + 3]
            ADD R3, R1, R2
            OUT R3
            HALT
        """
        hp = 1500
        top, _ = build_clocked_cpu8(src, half_period_rt=hp, ram_words=8)
        tb = CircuitHarness.for_module(top, validate=True, verify_crosstalk=False, settle=False)
        tb.step_rt(hp * 2)
        self.assertEqual(tb.read("clk"), 0)
        self.assertEqual(tb.read("pc"), 0)
        tb.write("rst", 0)
        tb.write("enable", 1)

        for _ in range(10):
            tb.step_rt(hp * 2)
            if tb.read("halted"):
                break

        self.assertEqual(tb.read("halted"), 1)
        self.assertEqual(tb.read("io_out"), 42)
        self.assertEqual(tb.read("pc"), 5)
        tb.sim.close()


if __name__ == "__main__":
    unittest.main()
