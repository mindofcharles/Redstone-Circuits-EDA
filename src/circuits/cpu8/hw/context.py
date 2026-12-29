"""Shared layout metadata and build context for RedCore-8 hardware assembly."""

from __future__ import annotations

from dataclasses import dataclass, field

from circuits.lib.layout import LayoutConfig
from rsceda.hdl.backplane import BackplaneRouter
from rsceda.hdl.floorplan import (
    OverpassJogAllocator,
    alloc_north_module_pins,
    drop_north_input,
    drop_north_side_input_along_z,
    drop_side_input_along_z,
    drop_south_input,
    find_low_congestion_x,
    place_in_north_slot,
    place_in_slot,
    route_planar_l_return,
    route_stacked_north_return,
    route_stacked_return,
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
    src_sides: dict[str, str] = field(default_factory=dict)
    dests: dict[str, list[int]] = field(default_factory=dict)
    dest_sides: dict[str, list[str]] = field(default_factory=dict)
    cursor_x: int = 12
    dual_sided: bool = False
    z_north: int | None = None
    z_mod_north: int = 72
    north_cursor_x: int = 12
    jog_alloc: OverpassJogAllocator | None = None
    return_decks: int = 1
    rom_inst: PlacedInstance | None = None
    ctrl_inst: PlacedInstance | None = None
    pc_inst: PlacedInstance | None = None
    rf_inst: PlacedInstance | None = None
    alu_inst: PlacedInstance | None = None
    halted_out_pos: Vec3 | None = None
    pc_ext_positions: tuple[Vec3, ...] = ()
    imm_i_nets: list[str] = field(default_factory=list)
    imm_s_nets: list[str] = field(default_factory=list)
    imm8_nets: list[str] = field(default_factory=list)

    def add_dest(self, bp_name: str, x_dst: int, side: str = "south") -> int:
        self.dests.setdefault(bp_name, []).append(x_dst)
        self.dest_sides.setdefault(bp_name, []).append(side)
        return x_dst

    def register_sources(self, mapping: dict[str, int], side: str = "south") -> None:
        self.sources.update(mapping)
        for name in mapping:
            self.src_sides[name] = side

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
        ret = route_stacked_return(
            self.m,
            pins=[(p, f"{out_prefix}_{b}", f"{name}.out_{b}") for b, p in enumerate(inst.bus_positions("out"))],
            z_turn_base=hi.z + 6,
            x_ret_start=x_ret_start,
            bp=self.bp,
            pitch=self.ret_pitch,
            num_decks=self.return_decks,
        )
        self.register_sources(ret, side="south")
        self.cursor_x = x_ret_start + 8 * self.ret_pitch + 6
        return inst

    def place_mux_multi(
        self,
        name: str,
        *,
        unit: Module,
        bus_nets: list[tuple[str, list[str]]],
        sel0_net: str,
        sel1_net: str,
        out_prefix: str,
    ) -> PlacedInstance:
        inst, _, hi = place_in_slot(
            self.m, unit, slot_x=self.cursor_x + self.col_clr, target_min_z=self.z_mod, rot_cw=1, name=name
        )
        for port_name, nets in bus_nets:
            for p_pin, net_name in zip(inst.bus_positions(port_name), nets):
                xd = self.bp.reserve_x(p_pin.x)
                self.add_dest(net_name, xd)
                drop_south_input(self.m, x_dst=xd, target=p_pin, net=f"bp_{net_name}", target_net="", y_bp=self.y_bp)
        p_sel0 = inst.port_pos("sel0")
        p_sel1 = inst.port_pos("sel1")
        xd_sel0 = self.bp.reserve_x(hi.x + self.col_clr)
        xd_sel1 = self.bp.reserve_x(hi.x + 2 * self.col_clr)
        self.add_dest(sel0_net, xd_sel0)
        self.add_dest(sel1_net, xd_sel1)
        for xd_s, p_s, s_net in ((xd_sel0, p_sel0, sel0_net), (xd_sel1, p_sel1, sel1_net)):
            drop_side_input_along_z(
                self.m, x_dst=xd_s, target=p_s, sdir=Direction.WEST, net=f"bp_{s_net}", target_net="", y_bp=self.y_bp
            )
        x_ret_start = xd_sel1 + self.col_clr + 2
        ret = route_stacked_return(
            self.m,
            pins=[(p, f"{out_prefix}_{b}", f"{name}.out_{b}") for b, p in enumerate(inst.bus_positions("out"))],
            z_turn_base=hi.z + 6,
            x_ret_start=x_ret_start,
            bp=self.bp,
            pitch=self.ret_pitch,
            num_decks=self.return_decks,
        )
        self.register_sources(ret, side="south")
        self.cursor_x = x_ret_start + 8 * self.ret_pitch + 6
        return inst

    def place_mux2_8_north(
        self,
        name: str,
        *,
        a_nets: list[str],
        b_nets: list[str],
        sel_net: str,
        out_prefix: str,
    ) -> PlacedInstance:
        assert self.z_north is not None and self.jog_alloc is not None
        z_bp = self.z_north
        z_max_mod = z_bp - self.z_mod_north
        slot_x = find_low_congestion_x(self.bp, self.north_cursor_x + self.col_clr + 4, 32, max_conflicts=3)
        inst, lo, hi = place_in_north_slot(
            self.m,
            self.mux2_unit,
            slot_x=slot_x,
            target_max_z=z_max_mod,
            rot_cw=3,
            name=name,
        )
        a_pins = inst.bus_positions("a")
        b_pins = inst.bus_positions("b")
        all_specs: list[tuple[Vec3, str, str]] = []
        for b, (pa, pb) in enumerate(zip(a_pins, b_pins)):
            all_specs.append((pa, a_nets[b], f"{name}.bit{b}.path_a"))
            all_specs.append((pb, b_nets[b], f"{name}.bit{b}.path_b"))
        allocs, max_xd = alloc_north_module_pins(
            self.bp, self.jog_alloc, [p.x for p, _, _ in all_specs]
        )
        for (p_pin, net_name, tnet), (xd, zb) in zip(all_specs, allocs):
            self.add_dest(net_name, xd, side="north")
            drop_north_input(
                self.m,
                x_dst=xd,
                target=p_pin,
                net=f"bp_{net_name}",
                target_net=tnet,
                z_bp=z_bp,
                y_bp=self.y_bp,
                z_bend=zb,
            )
        p_sel = inst.port_pos("sel")
        xd_sel = self.bp.alloc_x_west(lo.x - self.col_clr)
        self.add_dest(sel_net, xd_sel, side="north")
        drop_north_side_input_along_z(
            self.m,
            x_dst=xd_sel,
            target=p_sel,
            sdir=Direction.EAST,
            net=f"bp_{sel_net}",
            target_net=f"{name}.sel_spine",
            z_bp=z_bp,
            y_bp=self.y_bp,
        )
        ret, last_x = route_stacked_north_return(
            self.m,
            pins=[(p, f"{out_prefix}_{b}", f"{name}.out_{b}") for b, p in enumerate(inst.bus_positions("out"))],
            z_turn_base=lo.z - 6,
            x_ret_start=max(hi.x, max_xd) + 4,
            bp=self.bp,
            z_bp=z_bp,
            pitch=self.ret_pitch,
            num_decks=self.return_decks,
            use_free_x=True,
        )
        self.register_sources(ret, side="north")
        self.north_cursor_x = max(hi.x, max_xd, last_x) + 6
        return inst

    def place_mux_multi_north(
        self,
        name: str,
        *,
        unit: Module,
        bus_nets: list[tuple[str, list[str]]],
        sel0_net: str,
        sel1_net: str,
        out_prefix: str,
    ) -> PlacedInstance:
        assert self.z_north is not None and self.jog_alloc is not None
        z_bp = self.z_north
        z_max_mod = z_bp - self.z_mod_north
        span_w = 2 * len(bus_nets) * 8
        slot_x = find_low_congestion_x(
            self.bp,
            self.north_cursor_x + 2 * self.col_clr + 6,
            span_w,
            max_conflicts=max(4, span_w // 10),
        )
        inst, lo, hi = place_in_north_slot(
            self.m, unit, slot_x=slot_x, target_max_z=z_max_mod, rot_cw=3, name=name
        )
        all_specs: list[tuple[Vec3, str]] = []
        for port_name, nets in bus_nets:
            for p_pin, net_name in zip(inst.bus_positions(port_name), nets):
                all_specs.append((p_pin, net_name))
        allocs, max_xd = alloc_north_module_pins(
            self.bp, self.jog_alloc, [p.x for p, _ in all_specs]
        )
        for (p_pin, net_name), (xd, zb) in zip(all_specs, allocs):
            self.add_dest(net_name, xd, side="north")
            drop_north_input(
                self.m,
                x_dst=xd,
                target=p_pin,
                net=f"bp_{net_name}",
                target_net="",
                z_bp=z_bp,
                y_bp=self.y_bp,
                z_bend=zb,
            )
        p_sel0 = inst.port_pos("sel0")
        p_sel1 = inst.port_pos("sel1")
        xd_sel0 = self.bp.alloc_x_west(lo.x - self.col_clr)
        xd_sel1 = self.bp.alloc_x_west(xd_sel0 - self.col_clr)
        self.add_dest(sel0_net, xd_sel0, side="north")
        self.add_dest(sel1_net, xd_sel1, side="north")
        for xd_s, p_s, s_net in ((xd_sel0, p_sel0, sel0_net), (xd_sel1, p_sel1, sel1_net)):
            drop_north_side_input_along_z(
                self.m,
                x_dst=xd_s,
                target=p_s,
                sdir=Direction.EAST,
                net=f"bp_{s_net}",
                target_net="",
                z_bp=z_bp,
                y_bp=self.y_bp,
            )
        ret, last_x = route_stacked_north_return(
            self.m,
            pins=[(p, f"{out_prefix}_{b}", f"{name}.out_{b}") for b, p in enumerate(inst.bus_positions("out"))],
            z_turn_base=lo.z - 6,
            x_ret_start=max(hi.x, max_xd) + 4,
            bp=self.bp,
            z_bp=z_bp,
            pitch=self.ret_pitch,
            num_decks=self.return_decks,
            use_free_x=True,
        )
        self.register_sources(ret, side="north")
        self.north_cursor_x = max(hi.x, max_xd, last_x) + 6
        return inst
