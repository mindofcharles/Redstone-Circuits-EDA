"""Shared layout metadata, register-control helper, and build context for RV32I."""

from __future__ import annotations

from dataclasses import dataclass, field

from circuits.lib.layout import LayoutConfig
from rsceda.hdl.backplane import BackplaneRouter
from rsceda.hdl.floorplan import (
    allow_pin,
    drop_side_input_along_z,
    drop_south_input,
    place_in_slot,
    route_planar_l_return,
)
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.sim.types import Block, Direction, Vec3


@dataclass(frozen=True)
class Rv32iLayoutInfo:
    """Metadata describing the placed sub-modules of a built 3D Redstone RV32I CPU."""

    rom_words: int
    drom_words: int
    ram_words: int
    has_rodata: bool
    num_backplane_tracks: int
    pc_inst: PlacedInstance
    irom_inst: PlacedInstance
    ctrl_inst: PlacedInstance
    rf_inst: PlacedInstance
    alu_inst: PlacedInstance
    out_inst: PlacedInstance
    halt_inst: PlacedInstance


def _wire_register_ctrl(
    m: Module,
    bp: BackplaneRouter,
    inst: PlacedInstance,
    *,
    we_net: str,
    add_dest: object,
) -> None:
    """Connect rst, we, and clk of a rot_cw=1 Register cleanly without crosstalk."""
    y_bp = bp.y_dst
    col_clr = bp.col_clearance
    pair_bend = 1 if col_clr > 2 else 0
    rst_p = inst.port_pos("rst")
    we_p = inst.port_pos("we")
    clk_p = inst.port_pos("clk")

    xd_clk = bp.reserve_x(clk_p.x - 4)
    xd_rst = bp.reserve_x(rst_p.x)
    xd_we = bp.reserve_x(we_p.x + pair_bend)
    add_dest("clk", xd_clk)  # type: ignore[operator]
    add_dest("rst", xd_rst)  # type: ignore[operator]
    add_dest(we_net, xd_we)  # type: ignore[operator]

    drop_south_input(m, x_dst=xd_rst, target=rst_p, net="bp_rst", target_net="", y_bp=y_bp)
    drop_south_input(
        m, x_dst=xd_we, target=we_p, net=f"bp_{we_net}", target_net="", y_bp=y_bp
    )
    drop_south_input(
        m,
        x_dst=xd_clk,
        target=Vec3(xd_clk, 1, clk_p.z - 1),
        net="bp_clk",
        target_net="bp_clk",
        y_bp=y_bp,
    )
    m.set_block((xd_clk, 0, clk_p.z - 1), Block.solid(), allow_shared_solid=True)
    m.set_block((xd_clk, 1, clk_p.z - 1), Block.dust(), net="bp_clk")
    m.set_block((xd_clk + 1, 0, clk_p.z - 1), Block.solid(), allow_shared_solid=True)
    m.set_block((xd_clk + 1, 1, clk_p.z - 1), Block.repeater(Direction.EAST, delay=1), net="bp_clk")
    for xj in range(xd_clk + 2, clk_p.x + 1):
        m.set_block((xj, 0, clk_p.z - 1), Block.solid(), allow_shared_solid=True)
        m.set_block((xj, 1, clk_p.z - 1), Block.dust(), net="bp_clk")
    allow_pin(m, "bp_clk", clk_p)



@dataclass
class Rv32iBuildCtx:
    """Mutable floorplan state shared across RV32I hardware builder stages."""

    m: Module
    bp: BackplaneRouter
    cfg: LayoutConfig
    z_mod: int
    y_bp: int
    col_clr: int
    ret_pitch: int
    pair_bend: int
    mux2_32: Module
    reg32_unit: Module
    adder32_unit: Module
    sources: dict[str, int] = field(default_factory=dict)
    dests: dict[str, list[int]] = field(default_factory=dict)
    cursor_x: int = 12
    halt_inst: PlacedInstance | None = None
    halt_q: Vec3 | None = None
    out_inst: PlacedInstance | None = None
    ctrl_inst: PlacedInstance | None = None
    rf_inst: PlacedInstance | None = None
    io_we_ext_pos: Vec3 | None = None

    def add_dest(self, bp_name: str, x_dst: int) -> int:
        self.dests.setdefault(bp_name, []).append(x_dst)
        return x_dst

    def place_mux2_32(
        self,
        name: str,
        *,
        a_nets: list[str | None],
        b_nets: list[str | None],
        sel_net: str,
        out_prefix: str,
    ) -> PlacedInstance:
        inst, _, hi = place_in_slot(
            self.m, self.mux2_32, slot_x=self.cursor_x + self.col_clr, target_min_z=self.z_mod, rot_cw=1, name=name
        )
        for b, (pa, pb) in enumerate(zip(inst.bus_positions("a"), inst.bus_positions("b"))):
            an = a_nets[b]
            bn = b_nets[b]
            if an is not None:
                xda = self.bp.reserve_x(pa.x + self.pair_bend)
                self.add_dest(an, xda)
                drop_south_input(self.m, x_dst=xda, target=pa, net=f"bp_{an}", target_net="", y_bp=self.y_bp)
            if bn is not None:
                xdb = self.bp.reserve_x(pb.x - self.pair_bend)
                self.add_dest(bn, xdb)
                drop_south_input(self.m, x_dst=xdb, target=pb, net=f"bp_{bn}", target_net="", y_bp=self.y_bp)
        p_sel = inst.port_pos("sel")
        xd_sel = self.bp.reserve_x(p_sel.x + self.col_clr + self.pair_bend)
        self.add_dest(sel_net, xd_sel)
        drop_side_input_along_z(
            self.m, x_dst=xd_sel, target=p_sel, sdir=Direction.WEST, net=f"bp_{sel_net}", target_net="", y_bp=self.y_bp
        )
        x_ret_start = max(hi.x + 4, xd_sel + self.col_clr)
        ret = route_planar_l_return(
            self.m,
            pins=[(p, f"{out_prefix}_{b}", "") for b, p in enumerate(inst.bus_positions("out"))],
            z_turn_base=hi.z + 6,
            x_ret_start=x_ret_start,
            bp=self.bp,
            pitch=self.ret_pitch,
        )
        self.sources.update(ret)
        self.cursor_x = x_ret_start + 32 * self.ret_pitch + 6
        return inst
