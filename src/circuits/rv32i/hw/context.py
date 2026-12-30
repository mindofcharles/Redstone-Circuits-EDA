"""Shared layout metadata, register-control helper, and build context for RV32I."""

from __future__ import annotations

from dataclasses import dataclass, field

from circuits.lib.legacy.layout import LayoutConfig
from rsceda.hdl.backplane import BackplaneRouter
from rsceda.hdl.floorplan import (
    OverpassJogAllocator,
    alloc_north_module_pins,
    allow_pin,
    drop_north_input,
    drop_north_side_input_along_z,
    drop_side_input_along_z,
    drop_south_input,
    find_low_congestion_x,
    place_in_north_slot,
    place_in_slot,
    route_stacked_north_return,
    route_stacked_return,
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
    mux3_32: Module
    reg32_unit: Module
    adder32_unit: Module
    sources: dict[str, int] = field(default_factory=dict)
    src_sides: dict[str, str] = field(default_factory=dict)
    dests: dict[str, list[int]] = field(default_factory=dict)
    dest_sides: dict[str, list[str]] = field(default_factory=dict)
    cursor_x: int = 12
    dual_sided: bool = False
    z_north: int | None = None
    z_mod_north: int = 84
    north_cursor_x: int = 12
    jog_alloc: OverpassJogAllocator | None = None
    return_decks: int = 1
    halt_inst: PlacedInstance | None = None
    halt_q: Vec3 | None = None
    out_inst: PlacedInstance | None = None
    ctrl_inst: PlacedInstance | None = None
    rf_inst: PlacedInstance | None = None
    io_we_ext_pos: Vec3 | None = None
    la_lo_x: int = 0
    rf_lo_x: int = 0
    alu_lo_x: int = 0
    pc_lo_x: int = 0

    def add_dest(self, bp_name: str, x_dst: int, side: str = "south") -> int:
        self.dests.setdefault(bp_name, []).append(x_dst)
        self.dest_sides.setdefault(bp_name, []).append(side)
        return x_dst

    def register_sources(self, mapping: dict[str, int], side: str = "south") -> None:
        self.sources.update(mapping)
        for name in mapping:
            self.src_sides[name] = side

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
        ret = route_stacked_return(
            self.m,
            pins=[(p, f"{out_prefix}_{b}", "") for b, p in enumerate(inst.bus_positions("out"))],
            z_turn_base=hi.z + 6,
            x_ret_start=x_ret_start,
            bp=self.bp,
            pitch=self.ret_pitch,
            num_decks=self.return_decks,
        )
        self.register_sources(ret, side="south")
        self.cursor_x = x_ret_start + 32 * self.ret_pitch + 6
        return inst

    def place_mux2_32_north(
        self,
        name: str,
        *,
        a_nets: list[str | None],
        b_nets: list[str | None],
        sel_net: str,
        out_prefix: str,
    ) -> PlacedInstance:
        assert self.z_north is not None and self.jog_alloc is not None
        z_bp = self.z_north
        z_max_mod = z_bp - self.z_mod_north
        slot_x = find_low_congestion_x(self.bp, self.north_cursor_x + self.col_clr + 4, 128, max_conflicts=14)
        inst, lo, hi = place_in_north_slot(
            self.m, self.mux2_32, slot_x=slot_x, target_max_z=z_max_mod, rot_cw=3, name=name
        )
        specs: list[tuple[Vec3, str]] = []
        for b, (pa, pb) in enumerate(zip(inst.bus_positions("a"), inst.bus_positions("b"))):
            if a_nets[b] is not None:
                specs.append((pa, a_nets[b]))  # type: ignore[arg-type]
            if b_nets[b] is not None:
                specs.append((pb, b_nets[b]))  # type: ignore[arg-type]
        allocs, max_xd = alloc_north_module_pins(self.bp, self.jog_alloc, [p.x for p, _ in specs])
        for (p_pin, net_name), (xd, zb) in zip(specs, allocs):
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
        p_sel = inst.port_pos("sel")
        xd_sel = self.bp.alloc_x_west(lo.x - self.col_clr)
        self.add_dest(sel_net, xd_sel, side="north")
        drop_north_side_input_along_z(
            self.m,
            x_dst=xd_sel,
            target=p_sel,
            sdir=Direction.EAST,
            net=f"bp_{sel_net}",
            target_net="",
            z_bp=z_bp,
            y_bp=self.y_bp,
        )
        ret, last_x = route_stacked_north_return(
            self.m,
            pins=[(p, f"{out_prefix}_{b}", "") for b, p in enumerate(inst.bus_positions("out"))],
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

    def place_mux3_32(
        self,
        name: str,
        *,
        a_nets: list[str | None],
        b_nets: list[str | None],
        c_nets: list[str | None],
        sel0_net: str,
        sel1_net: str,
        out_prefix: str,
    ) -> PlacedInstance:
        inst, _, hi = place_in_slot(
            self.m, self.mux3_32, slot_x=self.cursor_x + self.col_clr, target_min_z=self.z_mod, rot_cw=1, name=name
        )
        for port_name, nets in (("a", a_nets), ("b", b_nets), ("c", c_nets)):
            for p_pin, net_name in zip(inst.bus_positions(port_name), nets):
                if net_name is None:
                    continue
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
            pins=[(p, f"{out_prefix}_{b}", "") for b, p in enumerate(inst.bus_positions("out"))],
            z_turn_base=hi.z + 6,
            x_ret_start=x_ret_start,
            bp=self.bp,
            pitch=self.ret_pitch,
            num_decks=self.return_decks,
        )
        self.register_sources(ret, side="south")
        self.cursor_x = x_ret_start + 32 * self.ret_pitch + 6
        return inst

    def place_mux3_32_north(
        self,
        name: str,
        *,
        a_nets: list[str | None],
        b_nets: list[str | None],
        c_nets: list[str | None],
        sel0_net: str,
        sel1_net: str,
        out_prefix: str,
    ) -> PlacedInstance:
        assert self.z_north is not None and self.jog_alloc is not None
        z_bp = self.z_north
        z_max_mod = z_bp - self.z_mod_north
        slot_x = find_low_congestion_x(
            self.bp, self.north_cursor_x + 2 * self.col_clr + 6, 192, max_conflicts=16
        )
        inst, lo, hi = place_in_north_slot(
            self.m, self.mux3_32, slot_x=slot_x, target_max_z=z_max_mod, rot_cw=3, name=name
        )
        specs: list[tuple[Vec3, str]] = []
        for port_name, nets in (("a", a_nets), ("b", b_nets), ("c", c_nets)):
            for p_pin, net_name in zip(inst.bus_positions(port_name), nets):
                if net_name is not None:
                    specs.append((p_pin, net_name))
        allocs, max_xd = alloc_north_module_pins(self.bp, self.jog_alloc, [p.x for p, _ in specs])
        for (p_pin, net_name), (xd, zb) in zip(specs, allocs):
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
            pins=[(p, f"{out_prefix}_{b}", "") for b, p in enumerate(inst.bus_positions("out"))],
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
