"""Shared layout metadata and build context for RedCore-8 hardware assembly."""

from __future__ import annotations

from dataclasses import dataclass, field

from circuits.lib.layout import LayoutConfig
from rsceda.hdl.backplane import BackplaneRouter
from rsceda.hdl.floorplan import (
    drop_side_input_along_z,
    drop_south_input,
    place_in_slot,
    route_planar_l_return,
)
from rsceda.hdl.module import Module, PlacedInstance
from rsceda.sim.types import Direction, Vec3


@dataclass(frozen=True)
class Cpu8LayoutInfo:
    """Metadata describing the placed sub-modules of a built RedCore-8 CPU."""

    rom_words: int
    ram_words: int
    rom_addr_bits: int
    ram_addr_bits: int
    pc_inst: PlacedInstance
    rom_inst: PlacedInstance
    ctrl_inst: PlacedInstance
    rf_inst: PlacedInstance
    alu_inst: PlacedInstance
    ram_inst: PlacedInstance
    out_inst: PlacedInstance



@dataclass
class Cpu8BuildCtx:
    """Mutable floorplan state shared across RedCore-8 hardware builder stages."""

    m: Module
    bp: BackplaneRouter
    cfg: LayoutConfig
    z_mod: int
    y_bp: int
    col_clr: int
    ret_pitch: int
    pair_bend: int
    reg8_unit: Module
    mux2_unit: Module
    sources: dict[str, int] = field(default_factory=dict)
    dests: dict[str, list[int]] = field(default_factory=dict)
    cursor_x: int = 12
    rom_inst: PlacedInstance | None = None
    ctrl_inst: PlacedInstance | None = None
    pc_inst: PlacedInstance | None = None
    rf_inst: PlacedInstance | None = None
    halted_out_pos: Vec3 | None = None
    pc_ext_positions: tuple[Vec3, ...] = ()
    imm_i_nets: list[str] = field(default_factory=list)
    imm_s_nets: list[str] = field(default_factory=list)
    imm8_nets: list[str] = field(default_factory=list)

    def add_dest(self, bp_name: str, x_dst: int) -> int:
        self.dests.setdefault(bp_name, []).append(x_dst)
        return x_dst

    def place_mux2_8(
        self,
        name: str,
        *,
        a_nets: list[str],
        b_nets: list[str],
        sel_net: str,
        out_prefix: str,
    ) -> PlacedInstance:
        inst, _, hi = place_in_slot(
            self.m, self.mux2_unit, slot_x=self.cursor_x + self.col_clr, target_min_z=self.z_mod, rot_cw=1, name=name
        )
        for b, (pa, pb) in enumerate(zip(inst.bus_positions("a"), inst.bus_positions("b"))):
            xda = self.bp.reserve_x(pa.x + self.pair_bend)
            xdb = self.bp.reserve_x(pb.x - self.pair_bend)
            self.add_dest(a_nets[b], xda)
            self.add_dest(b_nets[b], xdb)
            drop_south_input(
                self.m, x_dst=xda, target=pa, net=f"bp_{a_nets[b]}", target_net=f"{name}.bit{b}.path_a", y_bp=self.y_bp
            )
            drop_south_input(
                self.m, x_dst=xdb, target=pb, net=f"bp_{b_nets[b]}", target_net=f"{name}.bit{b}.path_b", y_bp=self.y_bp
            )
        p_sel = inst.port_pos("sel")
        xd_sel = self.bp.reserve_x(p_sel.x + self.col_clr + self.pair_bend)
        self.add_dest(sel_net, xd_sel)
        drop_side_input_along_z(
            self.m,
            x_dst=xd_sel,
            target=p_sel,
            sdir=Direction.WEST,
            net=f"bp_{sel_net}",
            target_net=f"{name}.sel_spine",
            y_bp=self.y_bp,
        )
        x_ret_start = max(hi.x + 4, xd_sel + self.col_clr)
        ret = route_planar_l_return(
            self.m,
            pins=[(p, f"{out_prefix}_{b}", f"{name}.out_{b}") for b, p in enumerate(inst.bus_positions("out"))],
            z_turn_base=hi.z + 6,
            x_ret_start=x_ret_start,
            bp=self.bp,
            pitch=self.ret_pitch,
        )
        self.sources.update(ret)
        self.cursor_x = x_ret_start + 8 * self.ret_pitch + 6
        return inst
