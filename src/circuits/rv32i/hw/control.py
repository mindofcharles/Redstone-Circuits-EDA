"""RV32I micro-ROM PLA control unit builder."""

from __future__ import annotations

from circuits.lib.memory import build_rom
from circuits.rv32i.hw.control_gating import wire_rv32i_control_gating
from circuits.rv32i.hw.control_tables import (
    _build_bmask_rom_words,
    _build_f3_rom_words,
    _build_mem_rom_words,
    _build_op_rom_words,
)
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def build_rv32i_control() -> Module:
    """Build the 3D Redstone PLA control unit for RV32I.

    Inputs (North edge, ``signal_dir=SOUTH``):
    - ``opcode5`` (5-bit): ``inst[6:2]``
    - ``funct3`` (3-bit): ``inst[14:12]``
    - ``addr_hi`` (5-bit): ``[addr[31], addr[28], addr[20], addr[16], addr[15]]``
    - ``bmask_key`` (4-bit): ``[addr[0], addr[1], funct3[0], funct3[1]]``

    Inputs (West edge, ``signal_dir=EAST``):
    - ``inst30``, ``alu_zero``, ``alu_res0``, ``rst``, ``halted_in``

    Outputs (South edge, ``y = 0``, ``signal_dir=SOUTH``):
    - ``rf_we``, ``pc_we``, ``halt_set``, ``io_we``, ``rodata_sel``, ``alu_b_sel``
    - ``bank_we`` (4-bit), ``alu_a_sel`` (2-bit), ``wb_sel`` (2-bit)
    - ``imm_fmt`` (3-bit), ``alu_op`` (4-bit), ``next_pc_sel`` (2-bit)
    """
    m = Module("rv32i_control")

    # Build all 4 micro-ROMs with col_pitch = 6 and align their South output edges onto z_rom!
    op_rom_u = build_rom(_build_op_rom_words(), width=17, col_pitch=6)
    f3_rom_u = build_rom(_build_f3_rom_words(), width=11, col_pitch=6)
    mem_rom_u = build_rom(_build_mem_rom_words(), width=4, col_pitch=6)
    bm_rom_u = build_rom(_build_bmask_rom_words(), width=4, col_pitch=6)

    # Find max z height across all 4 ROMs so all South edges align on z_rom!
    rom_units = [("op_rom", op_rom_u), ("f3_rom", f3_rom_u), ("mem_rom", mem_rom_u), ("bm_rom", bm_rom_u)]
    max_z = max(u.bounds()[1].z for _, u in rom_units)  # type: ignore[index]
    z_rom = max_z

    placed: dict[str, object] = {}
    col_xs: dict[str, int] = {}
    col_src_net: dict[str, str] = {}

    cur_x = 0
    for rname, u in rom_units:
        b = u.bounds()
        assert b is not None
        oz = z_rom - b[1].z
        inst = m.place(u, at=(cur_x - b[0].x, 0, oz), name=rname)
        placed[rname] = inst
        outs = inst.bus_positions("data")
        for idx, p in enumerate(outs):
            key = f"{rname}_{idx}"
            col_xs[key] = p.x
            col_src_net[key] = f"{rname}.bit_{idx}"
        cur_x = (cur_x - b[0].x) + b[1].x + 12

    # Helper: every ROM column runs straight South on y = 0 from z_rom + 1 to its end_z,
    # optionally passing through 1..3 COMPARATOR(SOUTH, SUBTRACT) gates at specified z_g rows!
    # Staggered gate Z rows (each spaced by 4 in Z, strictly South of z_rom):
    z_g_stop = z_rom + 6        # stop_wr = rst | halted_in  (for rf_we, io_we, bank_we[0..3])
    z_g_store = z_rom + 10      # ~is_store                  (for is_uart, is_finisher, bank_we[0..3])
    z_g_ram = z_rom + 14        # ~is_ram                    (for bank_we[0..3])
    z_g_opalu = z_rom + 18      # ~is_op_alu                 (for f3[0..2])
    z_g_br = z_rom + 22         # ~is_branch                 (for br_alu_op0/1/3 & br_cond cols)
    z_g_ninst30 = z_rom + 26    # ~inst30                    (for is_op_reg & is_op_imm)
    z_g_nsr = z_rom + 30        # ~is_sr                     (for is_op_imm)
    z_g_nzero = z_rom + 34      # ~alu_zero                  (for is_beq)
    z_g_zero = z_rom + 38       # alu_zero                   (for is_bne)
    z_g_nres0 = z_rom + 42      # ~alu_res0                  (for is_lt)
    z_g_res0 = z_rom + 46       # alu_res0                   (for is_ge)
    z_g_rst = z_rom + 50        # rst                        (for is_system & is_finisher -> halt_set)

    z_m_op0 = z_rom + 54
    z_m_op1 = z_rom + 60
    z_m_op3 = z_rom + 66
    z_m_halt = z_rom + 72
    z_m_npc0 = z_rom + 78
    z_out_final = z_rom + 90          # Clean aligned South output edge!

    # Define gate sequence [(z_g, side_net)] and stop_z for each column key.
    # Unused internal source columns (like ~is_store, ~is_ram, ~is_op_alu, ~is_branch, ~is_sr)
    # are tapped right at z_rom + 2 onto elevated East/West y = 3 spines instead of running to z_out!
    spine_only_cols = {
        "op_rom_11": ("nop_alu_sp", z_g_opalu, ["f3_rom_0", "f3_rom_1", "f3_rom_2"]),
        "op_rom_12": (
            "nbranch_sp",
            z_g_br,
            ["f3_rom_3", "f3_rom_4", "f3_rom_5", "f3_rom_7", "f3_rom_8", "f3_rom_9", "f3_rom_10"],
        ),
        "op_rom_16": (
            "nstore_sp",
            z_g_store,
            ["mem_rom_2", "mem_rom_3", "bm_rom_0", "bm_rom_1", "bm_rom_2", "bm_rom_3"],
        ),
        "f3_rom_6": ("nsr_sp", z_g_nsr, ["op_rom_14"]),
        "mem_rom_0": ("nram_sp", z_g_ram, ["bm_rom_0", "bm_rom_1", "bm_rom_2", "bm_rom_3"]),
    }

    col_gates: dict[str, list[tuple[int, str]]] = {
        "op_rom_0": [(z_g_stop, "stop_wr_sp")],
        "op_rom_13": [(z_g_ninst30, "ninst30_sp")],
        "op_rom_14": [(z_g_ninst30, "ninst30_sp"), (z_g_nsr, "nsr_sp")],
        "op_rom_15": [(z_g_rst, "rst_sp")],
        "f3_rom_0": [(z_g_opalu, "nop_alu_sp")],
        "f3_rom_1": [(z_g_opalu, "nop_alu_sp")],
        "f3_rom_2": [(z_g_opalu, "nop_alu_sp")],
        "f3_rom_3": [(z_g_br, "nbranch_sp")],
        "f3_rom_4": [(z_g_br, "nbranch_sp")],
        "f3_rom_5": [(z_g_br, "nbranch_sp")],
        "f3_rom_7": [(z_g_br, "nbranch_sp"), (z_g_nzero, "nalu_zero_sp")],
        "f3_rom_8": [(z_g_br, "nbranch_sp"), (z_g_zero, "alu_zero_sp")],
        "f3_rom_9": [(z_g_br, "nbranch_sp"), (z_g_nres0, "nalu_res0_sp")],
        "f3_rom_10": [(z_g_br, "nbranch_sp"), (z_g_res0, "alu_res0_sp")],
        "mem_rom_2": [(z_g_stop, "stop_wr_sp"), (z_g_store, "nstore_sp")],
        "mem_rom_3": [(z_g_store, "nstore_sp"), (z_g_rst, "rst_sp")],
        "bm_rom_0": [(z_g_stop, "stop_wr_sp"), (z_g_store, "nstore_sp"), (z_g_ram, "nram_sp")],
        "bm_rom_1": [(z_g_stop, "stop_wr_sp"), (z_g_store, "nstore_sp"), (z_g_ram, "nram_sp")],
        "bm_rom_2": [(z_g_stop, "stop_wr_sp"), (z_g_store, "nstore_sp"), (z_g_ram, "nram_sp")],
        "bm_rom_3": [(z_g_stop, "stop_wr_sp"), (z_g_store, "nstore_sp"), (z_g_ram, "nram_sp")],
    }

    # Columns that terminate early at a merge bar (instead of continuing to z_out_final):
    early_stop: dict[str, int] = {
        "f3_rom_3": z_m_op0 - 1,     # merges into f3_rom_0 -> alu_op[0]
        "f3_rom_4": z_m_op1 - 1,     # merges into f3_rom_1 -> alu_op[1]
        "op_rom_13": z_m_op3 - 1,    # merges into f3_rom_5 -> alu_op[3]
        "op_rom_14": z_m_op3 - 1,    # merges into f3_rom_5 -> alu_op[3]
        "mem_rom_3": z_m_halt - 1,   # merges into op_rom_15 -> halt_set
        "f3_rom_7": z_m_npc0 - 1,    # merges into op_rom_10 -> next_pc_sel[0]
        "f3_rom_8": z_m_npc0 - 1,    # merges into op_rom_10 -> next_pc_sel[0]
        "f3_rom_9": z_m_npc0 - 1,    # merges into op_rom_10 -> next_pc_sel[0]
        "f3_rom_10": z_m_npc0 - 1,   # merges into op_rom_10 -> next_pc_sel[0]
    }

    # Build all non-spine-only columns straight South from z_rom + 1 to stop_z!
    col_final_net: dict[str, str] = {}
    for key, x in col_xs.items():
        if key in spine_only_cols:
            continue
        gates = sorted(col_gates.get(key, []), key=lambda item: item[0])
        stop_z = early_stop.get(key, z_out_final)
        cur_net = f"{key}_s0"
        m.set_block((x, -1, z_rom + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((x, 0, z_rom + 1), Block.repeater(Direction.SOUTH, delay=1), net=cur_net)
        m.allow_net_coupling(col_src_net[key], cur_net)
        cur_z = z_rom + 2

        for g_idx, (zg, side_net) in enumerate(gates):
            if zg - 2 >= cur_z:
                route_straight(
                    m, (x, 0, cur_z), Direction.SOUTH, (zg - 2) - cur_z, repeater_interval=10, net=cur_net
                )
            m.set_block((x, -1, zg - 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, zg - 1), Block.repeater(Direction.SOUTH, delay=1), net=cur_net)
            next_net = f"{key}_s{g_idx + 1}"
            m.set_block((x, -1, zg), Block.solid(), allow_shared_solid=True)
            m.set_block(
                (x, 0, zg),
                Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
                net=next_net,
            )
            m.allow_net_coupling(cur_net, next_net)
            m.allow_net_coupling(side_net, next_net)
            m.set_block((x, -1, zg + 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 0, zg + 1), Block.repeater(Direction.SOUTH, delay=1), net=next_net)
            cur_net = next_net
            cur_z = zg + 2

        if stop_z >= cur_z:
            route_straight(
                m, (x, 0, cur_z), Direction.SOUTH, stop_z - cur_z, repeater_interval=10, net=cur_net
            )
        col_final_net[key] = cur_net

    # Helper to drop from an overhead spine at y = 3, z_sp = zg - 1 into comparator side at (xc - 1, 0, zg)
    def place_side_drops(zg: int, target_keys: list[str], net: str) -> None:
        for tkey in target_keys:
            xc = col_xs[tkey]
            m.set_block((xc - 3, 1, zg), Block.solid(), net=net)
            m.set_block((xc - 3, 2, zg), Block.dust(), net=net)
            m.set_block((xc - 2, -1, zg), Block.solid(), allow_shared_solid=True)
            m.set_block((xc - 2, 0, zg), Block.solid(), net=net)
            m.set_block((xc - 2, 1, zg), Block.dust(), net=net)
            m.set_block((xc - 1, -1, zg), Block.solid(), allow_shared_solid=True)
            m.set_block((xc - 1, 0, zg), Block.repeater(Direction.EAST, delay=1), net=net)

    # Helper for an internal ROM column: run South at y = 0 to zg - 5 (passing cleanly under all
    # earlier y = 3 East-West spines!), then climb y = 0 -> 3 over zg - 4 .. zg - 2 into z_sp = zg - 1!
    for src_key, (sp_net, zg, target_keys) in spine_only_cols.items():
        xs = col_xs[src_key]
        z_sp = zg - 1
        drop_xs = {col_xs[k] - 3 for k in target_keys}

        m.set_block((xs, -1, z_rom + 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xs, 0, z_rom + 1), Block.repeater(Direction.SOUTH, delay=1), net=sp_net)
        m.allow_net_coupling(col_src_net[src_key], sp_net)
        if zg - 7 >= z_rom + 2:
            route_straight(
                m,
                (xs, 0, z_rom + 2),
                Direction.SOUTH,
                (zg - 7) - (z_rom + 2),
                repeater_interval=10,
                net=sp_net,
            )
        # Boost to 15 at zg - 6, flat dust at zg - 5 (y = 0, 3 blocks below previous spine at zg - 5, y = 3!),
        # then climb GLASS stairs y = 1, 2, 3 at zg - 4, zg - 3, zg - 2 -> arrive at (xs, 3, z_sp) at power 11!
        m.set_block((xs, -1, zg - 6), Block.solid(), allow_shared_solid=True)
        m.set_block((xs, 0, zg - 6), Block.repeater(Direction.SOUTH, delay=1), net=sp_net)
        m.set_block((xs, -1, zg - 5), Block.solid(), allow_shared_solid=True)
        m.set_block((xs, 0, zg - 5), Block.dust(), net=sp_net)
        for s in range(1, 4):
            m.set_block((xs, s - 1, zg - 5 + s), Block.glass())
            m.set_block((xs, s, zg - 5 + s), Block.dust(), net=sp_net)
        m.set_block((xs, 2, z_sp), Block.glass())
        m.set_block((xs, 3, z_sp), Block.dust(), net=sp_net)

        # East wing and/or West wing along z_sp, y = 3!
        east_xs = [xd for xd in drop_xs if xd > xs]
        west_xs = [xd for xd in drop_xs if xd < xs]
        if east_xs:
            max_e = max(east_xs)
            m.set_block((xs + 1, 2, z_sp), Block.glass())
            m.set_block((xs + 1, 3, z_sp), Block.repeater(Direction.EAST, delay=1), net=sp_net)
            dist = 0
            for x in range(xs + 2, max_e + 1):
                if x in drop_xs:
                    m.set_block((x, 2, z_sp), Block.solid(), net=sp_net)
                    m.set_block((x, 3, z_sp), Block.dust(), net=sp_net)
                    dist += 1
                elif dist >= 8 and x < max_e:
                    m.set_block((x, 2, z_sp), Block.glass())
                    m.set_block((x, 3, z_sp), Block.repeater(Direction.EAST, delay=1), net=sp_net)
                    dist = 0
                else:
                    m.set_block((x, 2, z_sp), Block.glass())
                    m.set_block((x, 3, z_sp), Block.dust(), net=sp_net)
                    dist += 1
        if west_xs:
            min_w = min(west_xs)
            m.set_block((xs - 1, 2, z_sp), Block.glass())
            m.set_block((xs - 1, 3, z_sp), Block.repeater(Direction.WEST, delay=1), net=sp_net)
            dist = 0
            for x in range(xs - 2, min_w - 1, -1):
                if x in drop_xs:
                    m.set_block((x, 2, z_sp), Block.solid(), net=sp_net)
                    m.set_block((x, 3, z_sp), Block.dust(), net=sp_net)
                    dist += 1
                elif dist >= 8 and x > min_w:
                    m.set_block((x, 2, z_sp), Block.glass())
                    m.set_block((x, 3, z_sp), Block.repeater(Direction.WEST, delay=1), net=sp_net)
                    dist = 0
                else:
                    m.set_block((x, 2, z_sp), Block.glass())
                    m.set_block((x, 3, z_sp), Block.dust(), net=sp_net)
                    dist += 1
        if xs in drop_xs:
            m.set_block((xs, 2, z_sp), Block.solid(), net=sp_net, allow_overwrite=True)
        place_side_drops(zg, target_keys, sp_net)

    # Helper for West-edge external scalar inputs driving elevated East spines at y = 3, z = zg - 1!
    def build_west_spine(
        *,
        zg: int,
        target_keys: list[str],
        net: str,
        invert: bool,
        start_x: int = 0,
        feed_from_net: str | None = None,
    ) -> Vec3:
        z_sp = zg - 1
        drop_xs = {col_xs[k] - 3 for k in target_keys}
        max_drop_x = max(drop_xs)
        if invert:
            in_net = f"{net}_raw" if feed_from_net is None else feed_from_net
            if feed_from_net is None:
                m.set_block((start_x, 2, z_sp), Block.glass())
                m.set_block((start_x, 3, z_sp), Block.repeater(Direction.EAST, delay=1), net=in_net)
                m.set_block((start_x + 1, 2, z_sp), Block.glass())
                m.set_block((start_x + 1, 3, z_sp), Block.dust(), net=in_net)
            else:
                m.set_block((start_x, 2, z_sp), Block.glass())
                m.set_block((start_x, 3, z_sp), Block.dust(), net=in_net)
                m.set_block((start_x + 1, 2, z_sp), Block.glass())
                m.set_block((start_x + 1, 3, z_sp), Block.dust(), net=in_net)
            m.set_block((start_x + 2, 2, z_sp), Block.glass())
            m.set_block((start_x + 2, 3, z_sp), Block.target(), net=in_net)
            m.set_block((start_x + 3, 2, z_sp), Block.glass())
            m.set_block((start_x + 3, 3, z_sp), Block.torch(Direction.WEST), net=net)
            m.set_block((start_x + 4, 2, z_sp), Block.glass())
            m.set_block((start_x + 4, 3, z_sp), Block.repeater(Direction.EAST, delay=1), net=net)
            spine_x0 = start_x + 5
        else:
            m.set_block((start_x, 2, z_sp), Block.glass())
            m.set_block((start_x, 3, z_sp), Block.repeater(Direction.EAST, delay=1), net=net)
            if feed_from_net is not None:
                m.allow_net_coupling(feed_from_net, net)
            spine_x0 = start_x + 1

        dist = 0
        for x in range(spine_x0, max_drop_x + 1):
            if x in drop_xs:
                m.set_block((x, 2, z_sp), Block.solid(), net=net)
                m.set_block((x, 3, z_sp), Block.dust(), net=net)
                dist += 1
            elif dist >= 8 and x < max_drop_x:
                m.set_block((x, 2, z_sp), Block.glass())
                m.set_block((x, 3, z_sp), Block.repeater(Direction.EAST, delay=1), net=net)
                dist = 0
            else:
                m.set_block((x, 2, z_sp), Block.glass())
                m.set_block((x, 3, z_sp), Block.dust(), net=net)
                dist += 1

        place_side_drops(zg, target_keys, net)
        return Vec3(start_x, 3, z_sp)


    return wire_rv32i_control_gating(
        m,
        placed=placed,
        col_xs=col_xs,
        col_final_net=col_final_net,
        build_west_spine=build_west_spine,
        z_g_stop=z_g_stop,
        z_g_rst=z_g_rst,
        z_g_ninst30=z_g_ninst30,
        z_g_nzero=z_g_nzero,
        z_g_zero=z_g_zero,
        z_g_nres0=z_g_nres0,
        z_g_res0=z_g_res0,
        z_m_op0=z_m_op0,
        z_m_op1=z_m_op1,
        z_m_op3=z_m_op3,
        z_m_npc0=z_m_npc0,
        z_m_halt=z_m_halt,
        z_out_final=z_out_final,
    )
