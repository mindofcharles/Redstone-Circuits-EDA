"""Ultra-dense 3D bit-sliced 4-deck RedCore-8 v2 CPU hardware builder."""

from __future__ import annotations

from circuits.cpu8.hw.context import Cpu8LayoutInfo
from circuits.cpu8.hw.v2.control import build_cpu8_control_v2
from circuits.cpu8.hw.v2.immgen import build_cpu8_immgen
from circuits.cpu8.hw.v2.scalar_wiring import (
    wire_cpu8_v2_alu_zero,
    wire_cpu8_v2_ctrl_outputs,
    wire_cpu8_v2_ctrl_sources,
    wire_cpu8_v2_scalar_dests,
)
from circuits.lib.memory import build_hex_ram, build_hex_regfile, build_hex_rom
from circuits.lib.sliced import (
    WestSpineRouter,
    build_sliced_adder,
    build_sliced_alu,
    build_sliced_latch,
    build_sliced_mux3,
    build_sliced_mux4,
    build_sliced_reset_register,
    connect_north_pins_to_spine,
    place_bus_down_shaft,
    place_bus_run_z,
    place_bus_shift_x,
    place_bus_t_down,
    place_bus_t_up,
    place_bus_u_turn_west,
    place_bus_up_shaft,
    tap_south_bus_bits_west,
    tap_up_shaft_z,
    wire_highway_lane,
)
from rsceda.hdl.floorplan import allow_pin
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, Direction, Vec3

# 3 parallel 8-bit vertical highway lanes (col_pitch=2, 3-block air gaps between lanes)
_LANE_W = -18  # x = -18 .. -4
_LANE_M = 0    # x =   0 .. 14
_LANE_E = 18   # x =  18 .. 32

# Fixed 4-deck vertical heights (all multiples of 4 -> pure 1x1 up-shafts & 1x2 down-shafts)
_Y0 = 0
_Y1 = 48
_Y2 = 72
_Y3 = 104


def _allow_bus(m: Module, nets: list[str], pins: tuple[Vec3, ...]) -> None:
    for i, p in enumerate(pins):
        allow_pin(m, nets[i], p)


def _connect_straight_bus(
    m: Module,
    *,
    src_pins: tuple[Vec3, ...],
    dst_pins: tuple[Vec3, ...],
    nets: list[str],
) -> None:
    """Connect two aligned South-facing buses on the same (X, Y) plane."""
    y = src_pins[0].y
    z0 = src_pins[0].z + 1
    z1 = dst_pins[0].z - 1
    _allow_bus(m, nets, src_pins)
    _allow_bus(m, nets, dst_pins)
    if z1 >= z0:
        place_bus_run_z(m, width=len(nets), x0=src_pins[0].x, y=y, z0=z0, z1=z1, nets=nets)


def build_cpu8_v2(
    program: list[int] | tuple[int, ...],
    *,
    ram_words: int = 16,
    rom_words: int | None = None,
) -> tuple[Module, Cpu8LayoutInfo]:
    """Build the ultra-dense 3D bit-sliced 4-deck RedCore-8 v2 CPU.

    Uses Hex (4-bit analog) storage for ROM/RAM/RegisterFile and 100% pure-binary
    2-wide (``col_pitch=2``) bit-sliced datapath units stacked on 4 decks.

    External ports match ``build_cpu8`` 100%:
    - Inputs: ``clk`` (NORTH), ``rst`` (NORTH)
    - Outputs: ``pc`` (8-bit SOUTH), ``io_out`` (8-bit SOUTH), ``halted`` (1-bit SOUTH)
    """
    if not program:
        raise ValueError("program must contain at least one 16-bit instruction")
    if ram_words < 2 or (ram_words & (ram_words - 1)) != 0:
        raise ValueError("ram_words must be a power of two >= 2")

    eff_rom_words = 2
    while eff_rom_words < len(program):
        eff_rom_words <<= 1
    if rom_words is not None:
        if rom_words < len(program) or (rom_words & (rom_words - 1)) != 0:
            raise ValueError("rom_words must be a power of two >= len(program)")
        eff_rom_words = rom_words
    if eff_rom_words > 256:
        raise ValueError("RedCore-8 supports at most 256 instructions")

    padded_prog = [w & 0xFFFF for w in program] + [0] * (eff_rom_words - len(program))
    rom_ab = eff_rom_words.bit_length() - 1
    ram_ab = ram_words.bit_length() - 1

    m = Module(f"redcore8_v2_rom{eff_rom_words}_ram{ram_words}")

    # =========================================================================
    # 1. Place all submodules on 4 stacked decks (all data buses on x = 0..14)
    # =========================================================================
    z_mod = 12

    # --- Deck 0 (y0 = 0): alub_mux3 -> alu8, plus out_reg stacked above alub_mux3 ---
    alub_inst = m.place(build_sliced_mux3(8), at=(0, _Y0, z_mod), name="alub_mux3")
    alu_inst = m.place(build_sliced_alu(8), at=(0, _Y0, 38), name="alu")
    out_inst = m.place(build_sliced_reset_register(8, reset_value=0), at=(0, 20, z_mod), name="out_reg")
    _connect_straight_bus(
        m,
        src_pins=alub_inst.bus_positions("y"),
        dst_pins=alu_inst.bus_positions("b"),
        nets=[f"alu_b_{i}" for i in range(8)],
    )

    # --- Deck 1 (y1 = 48): rf -> ram ---
    rf_unit = build_hex_regfile(8, 8, zero_reg=True)
    rf_wx0 = rf_unit.buses["wdata"].positions[0].x
    rf_wz0 = rf_unit.buses["wdata"].positions[0].z
    rf_inst = m.place(rf_unit, at=(-rf_wx0, _Y1, z_mod - rf_wz0), name="rf")
    z_rf_out = rf_inst.bus_positions("rdata2")[0].z  # 110

    ram_unit = build_hex_ram(ram_words, 8)
    ram_wx0 = ram_unit.buses["wdata"].positions[0].x
    ram_wz0 = ram_unit.buses["wdata"].positions[0].z
    z_ram_in = z_rf_out + 12  # 122
    ram_inst = m.place(ram_unit, at=(-ram_wx0, _Y1, z_ram_in - ram_wz0), name="ram")
    z_ram_out = ram_inst.bus_positions("rdata")[0].z

    # --- Deck 2 (y2 = 72): npc_mux4 -> pc_reg -> pc1_add, plus ctrl behind pc1_add ---
    npc_inst = m.place(build_sliced_mux4(8), at=(0, _Y2, z_mod), name="npc_mux4")
    pc_inst = m.place(build_sliced_reset_register(8, reset_value=0), at=(0, _Y2, 46), name="pc")
    _connect_straight_bus(
        m,
        src_pins=npc_inst.bus_positions("y"),
        dst_pins=pc_inst.bus_positions("d"),
        nets=[f"next_pc_{i}" for i in range(8)],
    )
    pc1_inst = m.place(build_sliced_adder(8), at=(0, _Y2, 72), name="pc1_add")
    pc1_cin = pc1_inst.port_pos("cin")
    m.set_block((pc1_cin.x - 1, pc1_cin.y, pc1_cin.z), Block.redstone_block(), net="pc1_const_one")
    allow_pin(m, "pc1_const_one", pc1_cin)

    ctrl_inst = m.place(build_cpu8_control_v2(), at=(-42, 80, 134), name="ctrl")

    # --- Deck 3 (y3 = 104): wb_mux4, pcbr_add, rom -> ir_latch -> immgen ---
    wb_inst = m.place(build_sliced_mux4(8), at=(0, _Y3, z_mod), name="wb_mux4")
    pcbr_inst = m.place(build_sliced_adder(8), at=(0, _Y3, 72), name="pcbr_add")

    rom_unit = build_hex_rom(padded_prog, 16, align_pitch_2=True)
    rom_dx0 = rom_unit.buses["data"].positions[0].x
    rom_inst = m.place(rom_unit, at=(-rom_dx0, _Y3, 138), name="rom")
    z_rom_out = rom_inst.bus_positions("data")[0].z
    y_rom_hi = _Y3 + rom_unit.bounds()[1].y
    # Dynamic Deck-3 overhead bus heights (4-block aligned, cleanly above any 2-deck or 4-deck Hex ROM!)
    y_imms_ret = ((max(y_rom_hi + 2, _Y3 + 12) + 3) // 4) * 4  # 116 for rom<=16, 120 for rom32+
    y_wb_src = y_imms_ret + 8                                   # 124 for rom<=16, 128 for rom32+
    y_pcbr_src = y_wb_src + 4                                   # 128 for rom<=16, 132 for rom32+
    y_pl_base = y_pcbr_src + 8                                  # 136 for rom<=16, 140 for rom32+

    ir_inst = m.place(build_sliced_latch(16), at=(0, _Y3, z_rom_out + 2), name="ir_latch")
    _connect_straight_bus(
        m,
        src_pins=rom_inst.bus_positions("data"),
        dst_pins=ir_inst.bus_positions("d"),
        nets=[f"rom_d_{i}" for i in range(16)],
    )
    z_ir_out = ir_inst.bus_positions("q")[0].z

    z_imm_in = z_ir_out + 9
    imm_inst = m.place(build_cpu8_immgen(), at=(0, _Y3, z_imm_in), name="immgen")
    z_imm_out = imm_inst.bus_positions("imm8")[0].z

    x_east = m.bounds()[0].x - 8
    router = WestSpineRouter(m, x_east=x_east, y_base=0, n_cols=2)
    x_iface = x_east + 7

    # =========================================================================
    # 2. Register exact-Z East inputs (alu.op & ctrl side inputs)
    # =========================================================================
    z_ctrl_out = wire_cpu8_v2_ctrl_sources(m, router, alu_inst=alu_inst, ctrl_inst=ctrl_inst, x_iface=x_iface)
    z_south_shift = max(z_ram_out, z_imm_out + 2) + 2

    # =========================================================================
    # 3. Local inter-deck 8-bit/16-bit buses
    # =========================================================================
    pc_nets = [f"pc_{i}" for i in range(8)]
    rd1_nets = [f"rd1_{i}" for i in range(8)]
    rd2_nets = [f"rd2_{i}" for i in range(8)]
    wb_nets = [f"wb_{i}" for i in range(8)]
    pcbr_nets = [f"pcbr_{i}" for i in range(8)]
    pc1_nets = [f"pc1_{i}" for i in range(8)]
    ram_nets = [f"ram_{i}" for i in range(8)]
    alu_nets = [f"alu_{i}" for i in range(8)]
    imm8_nets = [f"imm8_{i}" for i in range(8)]
    imm_i_nets = [f"immi_{i}" for i in range(8)]
    imm_s_nets = [f"imms_{i}" for i in range(8)]
    inst_nets = [f"inst_{i}" for i in range(16)]

    # 3a. pc_reg.q (72, 66) -> 1x1 up-shaft at z = 70 (72 -> 104)
    _allow_bus(m, pc_nets, pc_inst.bus_positions("q"))
    _allow_bus(m, pc_nets, pc1_inst.bus_positions("a"))
    _allow_bus(m, pc_nets, pcbr_inst.bus_positions("b"))
    place_bus_run_z(m, width=8, x0=0, y=_Y2, z0=67, z1=68, nets=pc_nets)
    place_bus_up_shaft(
        m, width=8, x0=0, z=70, y_bot=_Y2, y_top=_Y3, nets=pc_nets, entry_dir=Direction.SOUTH, exit_dir=Direction.SOUTH
    )
    tap_up_shaft_z(m, width=8, x0=0, z=70, y=_Y2 + 4, nets=pc_nets, exit_dir=Direction.SOUTH)
    tap_up_shaft_z(m, width=rom_ab, x0=0, z=70, y=96, nets=pc_nets[:rom_ab], exit_dir=Direction.NORTH)
    connect_north_pins_to_spine(
        m,
        router,
        pins=[(Vec3(2 * b, 96, 69), f"pc_{b}", pc_nets[b]) for b in range(rom_ab)],
        z_turn_max=66,
        z_turn_min=14,
    )

    # 3b. rf.rdata1 (52->64) & rf.rdata2 (48->60 AND straight South into ram.wdata)
    _allow_bus(m, rd1_nets, rf_inst.bus_positions("rdata1"))
    _allow_bus(m, rd2_nets, rf_inst.bus_positions("rdata2"))
    _allow_bus(m, rd2_nets, ram_inst.bus_positions("wdata"))
    place_bus_up_shaft(
        m, width=8, x0=0, z=112, y_bot=_Y1 + 4, y_top=64, nets=rd1_nets, entry_dir=Direction.SOUTH, exit_dir=Direction.SOUTH
    )
    place_bus_run_z(m, width=8, x0=0, y=_Y1, z0=111, z1=114, nets=rd2_nets)
    place_bus_t_up(m, width=8, x0=0, z=116, y_bot=_Y1, y_top=60, nets=rd2_nets, exit_dir=Direction.SOUTH)
    place_bus_run_z(m, width=8, x0=0, y=_Y1, z0=118, z1=z_ram_in - 1, nets=rd2_nets)

    # 3c. wb_mux4.y (104->y_wb_src) -> Lane W; pcbr_add.sum (104->y_pcbr_src) -> Lane W
    _allow_bus(m, wb_nets, wb_inst.bus_positions("y"))
    place_bus_up_shaft(
        m, width=8, x0=0, z=46, y_bot=_Y3, y_top=y_wb_src, nets=wb_nets, entry_dir=Direction.SOUTH, exit_dir=Direction.SOUTH
    )
    z_wb_done = place_bus_shift_x(
        m, width=8, x0=_LANE_M, x1=_LANE_W, y=y_wb_src, z_start=48, nets=wb_nets, z_dir=Direction.SOUTH
    )

    _allow_bus(m, pcbr_nets, pcbr_inst.bus_positions("sum"))
    place_bus_up_shaft(
        m, width=8, x0=0, z=131, y_bot=_Y3, y_top=y_pcbr_src, nets=pcbr_nets, entry_dir=Direction.SOUTH, exit_dir=Direction.SOUTH
    )
    z_pcbr_done = place_bus_shift_x(
        m, width=8, x0=_LANE_M, x1=_LANE_W, y=y_pcbr_src, z_start=133, nets=pcbr_nets, z_dir=Direction.SOUTH
    )

    # 3d. alu.zero + alu.result[0..ram_ab-1] taps (BEFORE inst[0..15] so any rom_words fits cleanly!)
    _allow_bus(m, alu_nets, alu_inst.bus_positions("result"))
    wire_cpu8_v2_alu_zero(m, router, alu_inst=alu_inst)
    tap_south_bus_bits_west(
        m,
        router,
        width=8,
        tap_bits=list(range(ram_ab)),
        x0=0,
        y_bus=_Y0,
        z_start=199,
        z_end=z_south_shift - 1,
        bus_nets=alu_nets,
        spine_prefix="alu",
    )
    _allow_bus(m, ram_nets, ram_inst.bus_positions("rdata"))

    # 3e. ir_latch.q[0..15] -> T-down 104 -> 96 (NORTH to WestSpine!) & over-bridge -> immgen
    _allow_bus(m, inst_nets, ir_inst.bus_positions("q"))
    _allow_bus(m, inst_nets, imm_inst.bus_positions("inst"))
    z_ir_bridge_end = place_bus_t_down(
        m, width=16, x0=0, z=z_ir_out + 2, y=_Y3, y_bot=96, nets=inst_nets, exit_dir=Direction.NORTH
    )
    if z_imm_in - 1 >= z_ir_bridge_end + 1:
        place_bus_run_z(m, width=16, x0=0, y=_Y3, z0=z_ir_bridge_end + 1, z1=z_imm_in - 1, nets=inst_nets)
    connect_north_pins_to_spine(
        m,
        router,
        pins=[(Vec3(2 * b, 96, z_ir_out + 1), f"inst_{b}", inst_nets[b]) for b in range(16)],
        z_turn_max=z_ir_out - 2,
        z_turn_min=72,
    )

    # 3f. immgen.imm_s -> T-up 112 -> y_imms_ret -> Lane E North -> 180-deg U-turn -> drop -> pcbr_add.a
    _allow_bus(m, imm_s_nets, imm_inst.bus_positions("imm_s"))
    _allow_bus(m, imm_s_nets, pcbr_inst.bus_positions("a"))
    _allow_bus(m, imm_i_nets, imm_inst.bus_positions("imm_i"))
    _allow_bus(m, imm8_nets, imm_inst.bus_positions("imm8"))
    place_bus_t_up(
        m, width=8, x0=0, z=z_imm_out + 2, y_bot=_Y3 + 8, y_top=y_imms_ret, nets=imm_s_nets, exit_dir=Direction.NORTH
    )
    z_imms_e = place_bus_shift_x(
        m, width=8, x0=_LANE_M, x1=_LANE_E, y=y_imms_ret, z_start=z_imm_out, nets=imm_s_nets, z_dir=Direction.NORTH
    )
    place_bus_run_z(m, width=8, x0=_LANE_E, y=y_imms_ret, z0=z_imms_e - 1, z1=66, nets=imm_s_nets)
    place_bus_u_turn_west(m, width=8, x_src=_LANE_E, x_dst=_LANE_M, y=y_imms_ret, z_north=48, z_south=65, nets=imm_s_nets)
    place_bus_down_shaft(
        m, width=8, x0=0, z=67, y_top=y_imms_ret, y_bot=_Y3 + 4, nets=imm_s_nets, entry_dir=Direction.SOUTH, exit_dir=Direction.SOUTH
    )
    place_bus_run_z(m, width=8, x0=0, y=_Y3 + 4, z0=69, z1=71, nets=imm_s_nets)

    # 3g. pc1_add.sum -> straight South under ctrl on y = 72; T-up 72 -> 76 at z_south_shift - 2 for Lane E
    _allow_bus(m, pc1_nets, pc1_inst.bus_positions("sum"))
    z_pc1_split = z_south_shift - 2
    place_bus_run_z(m, width=8, x0=0, y=_Y2, z0=130, z1=z_pc1_split - 2, nets=pc1_nets)
    place_bus_t_up(m, width=8, x0=0, z=z_pc1_split, y_bot=_Y2, y_top=_Y2 + 4, nets=pc1_nets, exit_dir=Direction.SOUTH)

    # 3h. Control unit South outputs -> WestSpineRouter on y = 80
    z_ctrl_turn_max = wire_cpu8_v2_ctrl_outputs(m, router, ctrl_inst=ctrl_inst, z_ctrl_out=z_ctrl_out)
    z_south_up = max(z_south_shift + 18, z_ctrl_turn_max + 2)

    # =========================================================================
    # 4. Wire the 3-Lane Monotone Vertical Highway (South Bank -> Top Plenum -> North Bank)
    # =========================================================================
    z_dn_base = -22
    z_shift_north = -10

    _allow_bus(m, pc1_nets, wb_inst.bus_positions("d"))
    _allow_bus(m, ram_nets, wb_inst.bus_positions("b"))
    _allow_bus(m, alu_nets, wb_inst.bus_positions("a"))
    _allow_bus(m, alu_nets, npc_inst.bus_positions("d"))
    _allow_bus(m, imm8_nets, wb_inst.bus_positions("c"))
    _allow_bus(m, imm8_nets, npc_inst.bus_positions("c"))
    _allow_bus(m, pc1_nets, npc_inst.bus_positions("a"))
    _allow_bus(m, rd1_nets, alu_inst.bus_positions("a"))
    _allow_bus(m, rd1_nets, out_inst.bus_positions("d"))
    _allow_bus(m, rd2_nets, alub_inst.bus_positions("a"))
    _allow_bus(m, pcbr_nets, npc_inst.bus_positions("b"))
    _allow_bus(m, wb_nets, rf_inst.bus_positions("wdata"))
    _allow_bus(m, imm_s_nets, alub_inst.bus_positions("c"))
    _allow_bus(m, imm_i_nets, alub_inst.bus_positions("b"))

    # Lane M (x = 0..14)
    wire_highway_lane(
        m,
        width=8,
        lane_x=_LANE_M,
        specs=[
            (pc1_nets, _Y2, y_pl_base, _Y3 + 16, False, z_pc1_split + 1, False, z_mod),
            (ram_nets, _Y1, y_pl_base + 4, _Y3 + 4, False, z_ram_out, False, z_mod),
            (alu_nets, _Y0, y_pl_base + 8, _Y3, False, z_south_shift - 1, False, -7),
        ],
        z_up_base=z_south_up,
        z_dn_base=z_dn_base,
        z_shift_south=z_south_shift,
        z_shift_north=z_shift_north,
    )
    z_alu_br = place_bus_t_down(m, width=8, x0=_LANE_M, z=-6, y=_Y3, y_bot=_Y2 + 16, nets=alu_nets, exit_dir=Direction.SOUTH)
    place_bus_run_z(m, width=8, x0=_LANE_M, y=_Y3, z0=z_alu_br + 1, z1=z_mod - 1, nets=alu_nets)
    place_bus_run_z(m, width=8, x0=_LANE_M, y=_Y2 + 16, z0=-4, z1=z_mod - 1, nets=alu_nets)

    # Lane E (x = 18..32)
    wire_highway_lane(
        m,
        width=8,
        lane_x=_LANE_E,
        specs=[
            (imm8_nets, _Y3, y_pl_base, _Y3 + 12, True, z_imm_out, False, -19),
            (pc1_nets, _Y2 + 4, y_pl_base + 4, _Y2, True, z_pc1_split + 1, True, z_mod),
            (rd1_nets, 64, y_pl_base + 8, 12, True, 113, True, 9),
            (rd2_nets, 60, y_pl_base + 12, _Y0, True, 117, True, z_mod),
        ],
        z_up_base=z_south_up,
        z_dn_base=z_dn_base,
        z_shift_south=z_south_shift,
        z_shift_north=z_shift_north,
    )
    z_imm8_br = place_bus_t_down(
        m, width=8, x0=_LANE_E, z=-18, y=_Y3 + 12, y_bot=_Y2 + 12, nets=imm8_nets, exit_dir=Direction.SOUTH
    )
    if z_shift_north - 1 >= z_imm8_br + 1:
        place_bus_run_z(m, width=8, x0=_LANE_E, y=_Y3 + 12, z0=z_imm8_br + 1, z1=z_shift_north - 1, nets=imm8_nets)
    z_imm8_w1 = place_bus_shift_x(
        m, width=8, x0=_LANE_E, x1=_LANE_M, y=_Y3 + 12, z_start=z_shift_north, nets=imm8_nets, z_dir=Direction.SOUTH
    )
    place_bus_run_z(m, width=8, x0=_LANE_M, y=_Y3 + 12, z0=z_imm8_w1 + 1, z1=z_mod - 1, nets=imm8_nets)

    place_bus_run_z(m, width=8, x0=_LANE_E, y=_Y2 + 12, z0=-16, z1=z_shift_north - 1, nets=imm8_nets)
    z_imm8_w2 = place_bus_shift_x(
        m, width=8, x0=_LANE_E, x1=_LANE_M, y=_Y2 + 12, z_start=z_shift_north, nets=imm8_nets, z_dir=Direction.SOUTH
    )
    place_bus_run_z(m, width=8, x0=_LANE_M, y=_Y2 + 12, z0=z_imm8_w2 + 1, z1=z_mod - 1, nets=imm8_nets)

    place_bus_t_up(m, width=8, x0=_LANE_M, z=10, y_bot=12, y_top=20, nets=rd1_nets, exit_dir=Direction.SOUTH)
    place_bus_run_z(m, width=8, x0=_LANE_M, y=12, z0=12, z1=34, nets=rd1_nets)
    place_bus_down_shaft(
        m, width=8, x0=_LANE_M, z=36, y_top=12, y_bot=_Y0 + 4, nets=rd1_nets, entry_dir=Direction.SOUTH, exit_dir=Direction.SOUTH
    )

    # Lane W (x = -18..-4)
    wire_highway_lane(
        m,
        width=8,
        lane_x=_LANE_W,
        specs=[
            (pcbr_nets, y_pcbr_src, y_pl_base, _Y2 + 4, False, z_pcbr_done, True, z_mod),
            (wb_nets, y_wb_src, y_pl_base + 4, _Y1, False, z_wb_done, True, z_mod),
            (imm_s_nets, _Y3 + 8, y_pl_base + 8, _Y0 + 8, True, z_imm_out + 3, True, z_mod),
            (imm_i_nets, _Y3 + 4, y_pl_base + 12, _Y0 + 4, True, z_imm_out, True, z_mod),
        ],
        z_up_base=z_south_up,
        z_dn_base=z_dn_base,
        z_shift_south=z_south_shift,
        z_shift_north=z_shift_north,
    )

    # =========================================================================
    # 5. Wire scalar destinations + external clk/rst, build router, expose ports
    # =========================================================================
    p_clk_ext, p_rst_ext = wire_cpu8_v2_scalar_dests(
        m,
        router,
        alub_inst=alub_inst,
        out_inst=out_inst,
        rf_inst=rf_inst,
        ram_inst=ram_inst,
        npc_inst=npc_inst,
        pc_inst=pc_inst,
        ctrl_inst=ctrl_inst,
        wb_inst=wb_inst,
        rom_inst=rom_inst,
        ir_inst=ir_inst,
        x_iface=x_iface,
        z_rf_out=z_rf_out,
        z_rom_out=z_rom_out,
        z_south_up=z_south_up,
    )
    router.build()

    m.add_port("clk", p_clk_ext, PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_port("rst", p_rst_ext, PortDirection.INPUT, signal_dir=Direction.NORTH)
    m.add_bus("pc", pc_inst.bus_positions("q"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("io_out", out_inst.bus_positions("q"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("halted", ctrl_inst.port_pos("halted"), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)

    info = Cpu8LayoutInfo(
        rom_words=eff_rom_words,
        ram_words=ram_words,
        rom_addr_bits=rom_ab,
        ram_addr_bits=ram_ab,
        pc_inst=pc_inst,
        rom_inst=rom_inst,
        ctrl_inst=ctrl_inst,
        rf_inst=rf_inst,
        alu_inst=alu_inst,
        ram_inst=ram_inst,
        out_inst=out_inst,
    )
    return m, info


__all__ = ["build_cpu8_v2"]
