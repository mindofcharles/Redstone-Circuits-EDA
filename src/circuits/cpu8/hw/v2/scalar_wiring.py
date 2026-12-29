"""WestSpineRouter scalar control/address wiring and external clk/rst ports for RedCore-8 v2."""

from __future__ import annotations

from circuits.lib.sliced import (
    WestSpineRouter,
    connect_south_pins_to_spine,
    connect_spine_bus_to_south_pins,
    connect_spine_to_east_pin,
    route_scalar_x,
)
from rsceda.hdl.floorplan import allow_pin
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.sim.types import Block, Direction, Vec3


def wire_cpu8_v2_ctrl_sources(
    m: Module,
    router: WestSpineRouter,
    *,
    alu_inst: PlacedInstance,
    ctrl_inst: PlacedInstance,
    x_iface: int,
) -> int:
    """Register exact-Z East inputs (``alu.op``, ``ctrl`` side inputs) and return ``ctrl`` output Z."""
    for b, p in enumerate(alu_inst.bus_positions("op")):
        connect_spine_to_east_pin(m, router, net=f"alu_op_{b}", pin=p, x_jog=x_iface + 1)

    ctrl_side_specs = [
        ("rst", ctrl_inst.port_pos("rst")),
        ("inst_0", ctrl_inst.bus_positions("func")[0]),
        ("inst_1", ctrl_inst.bus_positions("func")[1]),
        ("inst_2", ctrl_inst.bus_positions("func")[2]),
        ("alu_zero", ctrl_inst.port_pos("alu_zero")),
        ("alu_0", ctrl_inst.port_pos("alu_res0")),
    ]
    for idx, (snet, pin) in enumerate(ctrl_side_specs):
        connect_spine_to_east_pin(m, router, net=snet, pin=pin, x_jog=x_iface + 2 + 2 * idx)

    return ctrl_inst.port_pos("rf_we").z


def wire_cpu8_v2_ctrl_outputs(
    m: Module,
    router: WestSpineRouter,
    *,
    ctrl_inst: PlacedInstance,
    z_ctrl_out: int,
) -> int:
    """Turn all 14 control unit South outputs West into ``WestSpineRouter`` on ``y = 80``."""
    ctrl_out_pins = [
        (ctrl_inst.port_pos("rf_we"), "rf_we", ""),
        (ctrl_inst.port_pos("ram_we"), "ram_we", ""),
        (ctrl_inst.port_pos("out_we"), "out_we", ""),
        (ctrl_inst.port_pos("pc_we"), "pc_we", ""),
        (ctrl_inst.bus_positions("alu_b_sel")[0], "alu_b_sel_0", ""),
        (ctrl_inst.bus_positions("alu_b_sel")[1], "alu_b_sel_1", ""),
        (ctrl_inst.bus_positions("wb_sel")[0], "wb_sel_0", ""),
        (ctrl_inst.bus_positions("wb_sel")[1], "wb_sel_1", ""),
        (ctrl_inst.bus_positions("alu_op")[0], "alu_op_0", ""),
        (ctrl_inst.bus_positions("alu_op")[1], "alu_op_1", ""),
        (ctrl_inst.bus_positions("alu_op")[2], "alu_op_2", ""),
        (ctrl_inst.bus_positions("alu_op")[3], "alu_op_3", ""),
        (ctrl_inst.bus_positions("next_pc_sel")[0], "npc_sel_0", ""),
        (ctrl_inst.bus_positions("next_pc_sel")[1], "npc_sel_1", ""),
    ]
    return connect_south_pins_to_spine(m, router, pins=ctrl_out_pins, z_turn_base=z_ctrl_out + 2)


def wire_cpu8_v2_alu_zero(m: Module, router: WestSpineRouter, *, alu_inst: PlacedInstance) -> None:
    """Connect ``alu.zero`` (West-facing on ``y = 2``) into ``WestSpineRouter``."""
    p_az = alu_inst.port_pos("zero")
    p_az_sp = router.add_source("alu_zero", pos=p_az, mod_net="", z_min=p_az.z, z_max=p_az.z + 6)
    allow_pin(m, "sp_alu_zero", p_az)
    if p_az_sp.z == p_az.z:
        route_scalar_x(m, y=p_az.y, z=p_az.z, x0=p_az.x - 1, x1=p_az_sp.x + 1, net="sp_alu_zero")
        return
    m.set_block((p_az.x - 1, p_az.y - 1, p_az.z), Block.glass())
    m.set_block((p_az.x - 1, p_az.y, p_az.z), Block.dust(), net="sp_alu_zero")
    for zz in range(p_az.z + 1, p_az_sp.z + 1):
        m.set_block((p_az.x - 1, p_az.y - 1, zz), Block.glass())
        m.set_block(
            (p_az.x - 1, p_az.y, zz),
            Block.repeater(Direction.SOUTH, delay=1) if zz == p_az.z + 1 else Block.dust(),
            net="sp_alu_zero",
        )
    m.set_block((p_az.x - 2, p_az.y - 1, p_az_sp.z), Block.glass())
    m.set_block((p_az.x - 2, p_az.y, p_az_sp.z), Block.repeater(Direction.WEST, delay=1), net="sp_alu_zero")
    route_scalar_x(m, y=p_az.y, z=p_az_sp.z, x0=p_az.x - 3, x1=p_az_sp.x + 1, net="sp_alu_zero")


def wire_cpu8_v2_scalar_dests(
    m: Module,
    router: WestSpineRouter,
    *,
    alub_inst: PlacedInstance,
    out_inst: PlacedInstance,
    rf_inst: PlacedInstance,
    ram_inst: PlacedInstance,
    npc_inst: PlacedInstance,
    pc_inst: PlacedInstance,
    ctrl_inst: PlacedInstance,
    wb_inst: PlacedInstance,
    rom_inst: PlacedInstance,
    ir_inst: PlacedInstance,
    x_iface: int,
    z_rf_out: int,
    z_rom_out: int,
    z_south_up: int,
) -> tuple[Vec3, Vec3]:
    """Connect all remaining scalar destinations + external ``clk`` / ``rst`` ports.

    Returns ``(clk_port_pos, rst_port_pos)``.
    """
    # Deck 1 rf.clk/we FIRST (tightly bounded z in [9..17] between wb X-shift and rf.clk/we!)
    connect_spine_bus_to_south_pins(
        m,
        router,
        pins=[(rf_inst.port_pos("clk"), "clk", ""), (rf_inst.port_pos("we"), "rf_we", "")],
        z_max=rf_inst.port_pos("clk").z - 2,
        z_min=9,
    )

    # Deck 0 East-facing scalar pins
    connect_spine_to_east_pin(m, router, net="alu_b_sel_0", pin=alub_inst.port_pos("sel0"), x_jog=x_iface + 2, z_min=-34, z_max=22)
    connect_spine_to_east_pin(m, router, net="alu_b_sel_1", pin=alub_inst.port_pos("sel1"), x_jog=x_iface + 4, z_min=14, z_max=36)
    connect_spine_to_east_pin(m, router, net="rst", pin=out_inst.port_pos("rst"), x_jog=x_iface + 2, z_min=-34, z_max=19)
    connect_spine_to_east_pin(m, router, net="clk", pin=out_inst.port_pos("clk"), x_jog=x_iface + 4, z_min=15, z_max=26)
    connect_spine_to_east_pin(m, router, net="out_we", pin=out_inst.port_pos("we"), x_jog=x_iface + 6, z_min=23, z_max=36)

    # Deck 1 address & ram control pins
    for bus_name, bit_off in (("raddr2", 3), ("waddr", 9), ("raddr1", 6)):
        pins = rf_inst.bus_positions(bus_name)
        connect_spine_bus_to_south_pins(
            m,
            router,
            pins=[(p, f"inst_{bit_off + b}", "") for b, p in enumerate(pins)],
            z_max=pins[0].z - 2,
            z_min=-19,
        )
    connect_spine_bus_to_south_pins(
        m,
        router,
        pins=[(p, f"alu_{b}", "") for b, p in enumerate(ram_inst.bus_positions("addr"))],
        z_max=ram_inst.bus_positions("addr")[0].z - 2,
        z_min=z_rf_out + 2,
    )
    connect_spine_bus_to_south_pins(
        m,
        router,
        pins=[(ram_inst.port_pos("clk"), "clk", ""), (ram_inst.port_pos("we"), "ram_we", "")],
        z_max=ram_inst.port_pos("clk").z - 2,
        z_min=z_rf_out + 2,
    )

    # Deck 2 npc_mux4, pc_reg, ctrl.opcode
    connect_spine_to_east_pin(m, router, net="npc_sel_0", pin=npc_inst.port_pos("sel0"), x_jog=x_iface + 2, z_min=-34, z_max=31)
    connect_spine_to_east_pin(m, router, net="npc_sel_1", pin=npc_inst.port_pos("sel1"), x_jog=x_iface + 4, z_min=14, z_max=44)
    connect_spine_to_east_pin(m, router, net="rst", pin=pc_inst.port_pos("rst"), x_jog=x_iface + 2, z_min=36, z_max=53)
    connect_spine_to_east_pin(m, router, net="clk", pin=pc_inst.port_pos("clk"), x_jog=x_iface + 4, z_min=49, z_max=60)
    connect_spine_to_east_pin(m, router, net="pc_we", pin=pc_inst.port_pos("we"), x_jog=x_iface + 6, z_min=57, z_max=76)
    connect_spine_bus_to_south_pins(
        m,
        router,
        pins=[(p, f"inst_{12 + b}", "") for b, p in enumerate(ctrl_inst.bus_positions("opcode"))],
        z_max=ctrl_inst.bus_positions("opcode")[0].z - 2,
        z_min=70,
    )

    # Deck 3 wb_mux4, rom.addr, ir_latch.lock
    connect_spine_to_east_pin(m, router, net="wb_sel_0", pin=wb_inst.port_pos("sel0"), x_jog=x_iface + 2, z_min=-34, z_max=31)
    connect_spine_to_east_pin(m, router, net="wb_sel_1", pin=wb_inst.port_pos("sel1"), x_jog=x_iface + 4, z_min=14, z_max=44)
    connect_spine_bus_to_south_pins(
        m,
        router,
        pins=[(p, f"pc_{b}", "") for b, p in enumerate(rom_inst.bus_positions("addr"))],
        z_max=rom_inst.bus_positions("addr")[0].z - 2,
        z_min=70,
    )
    connect_spine_to_east_pin(
        m, router, net="clk", pin=ir_inst.port_pos("lock"), x_jog=x_iface + 2, z_min=z_rom_out, z_max=z_south_up + 10
    )

    # External clk & rst inputs at South-West corner (y = 0, signal_dir = NORTH)
    p_rst_sp = router.add_source("rst", pos=Vec3(x_iface + 1, 0, z_south_up + 4), mod_net="bp_rst", z_min=z_south_up + 3)
    p_clk_sp = router.add_source("clk", pos=Vec3(x_iface + 1, 0, p_rst_sp.z + 3), mod_net="bp_clk", z_min=p_rst_sp.z + 3)

    x_clk_in = x_iface + 2
    x_rst_in = x_iface + 6
    z_ext_port = p_clk_sp.z + 4

    m.allow_net_coupling("bp_clk", "sp_clk")
    for z in range(z_ext_port, p_clk_sp.z - 1, -1):
        m.set_block((x_clk_in, -1, z), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (x_clk_in, 0, z),
            Block.repeater(Direction.NORTH, delay=1) if z == z_ext_port else Block.dust(),
            net="bp_clk",
        )
    m.set_block((x_iface + 1, -1, p_clk_sp.z), Block.solid(), allow_shared_solid=True)
    m.set_block((x_iface + 1, 0, p_clk_sp.z), Block.repeater(Direction.WEST, delay=1), net="bp_clk")

    m.allow_net_coupling("bp_rst", "sp_rst")
    for z in range(z_ext_port, p_rst_sp.z - 1, -1):
        m.set_block((x_rst_in, -1, z), Block.solid(), allow_shared_solid=True)
        m.set_block(
            (x_rst_in, 0, z),
            Block.repeater(Direction.NORTH, delay=1) if z == z_ext_port else Block.dust(),
            net="bp_rst",
        )
    m.set_block((x_rst_in - 1, -1, p_rst_sp.z), Block.solid(), allow_shared_solid=True)
    m.set_block((x_rst_in - 1, 0, p_rst_sp.z), Block.repeater(Direction.WEST, delay=1), net="bp_rst")
    route_scalar_x(m, y=0, z=p_rst_sp.z, x0=x_rst_in - 2, x1=x_iface + 1, net="bp_rst")

    return Vec3(x_clk_in, 0, z_ext_port), Vec3(x_rst_in, 0, z_ext_port)


__all__ = [
    "wire_cpu8_v2_alu_zero",
    "wire_cpu8_v2_ctrl_outputs",
    "wire_cpu8_v2_ctrl_sources",
    "wire_cpu8_v2_scalar_dests",
]
