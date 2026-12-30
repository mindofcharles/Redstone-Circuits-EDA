"""Multi-port clocked RegisterFile and addressable static RAM builders."""

from __future__ import annotations

from circuits.lib.common.gates import build_and_gate
from circuits.lib.legacy.layout import LayoutConfig, resolve_layout
from circuits.lib.legacy.memory.latches import build_d_flip_flop
from circuits.lib.legacy.memory.ram_3d import build_memory_array_3d
from circuits.lib.legacy.mux import build_decoder
from rsceda.hdl.module import Module, PortDirection
from rsceda.hdl.routing import route_straight
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _build_memory_array(
    *,
    name: str,
    num_words: int,
    width: int,
    dual_read: bool,
    zero_reg: bool,
    row_pitch: int | None = None,
    col_pitch: int | None = None,
    layout: LayoutConfig | str | None = None,
) -> Module:
    """Compact 3D multi-layer memory array builder shared by RegisterFile and RAM."""
    if num_words < 2 or (num_words & (num_words - 1)) != 0:
        raise ValueError("num_words must be a power of two >= 2")
    if width < 1:
        raise ValueError("width must be at least 1")

    cfg = resolve_layout(layout)
    if cfg.alu_unified_core and row_pitch is None and col_pitch is None:
        return build_memory_array_3d(
            name=name,
            num_words=num_words,
            width=width,
            dual_read=dual_read,
            zero_reg=zero_reg,
        )
    eff_row_pitch = cfg.mem_row_pitch if row_pitch is None else row_pitch
    eff_col_pitch = cfg.mem_col_pitch if col_pitch is None else col_pitch
    if eff_row_pitch < 8:
        raise ValueError("row_pitch must be at least 8")
    if eff_col_pitch < 14:
        raise ValueError("col_pitch must be at least 14")

    addr_bits = num_words.bit_length() - 1
    row_pitch = eff_row_pitch
    col_pitch = eff_col_pitch
    m = Module(name)

    dff_unit = build_d_flip_flop()
    dec_unit = build_decoder(addr_bits, row_pitch=row_pitch)
    dec_bounds = dec_unit.bounds()
    assert dec_bounds is not None
    dec_w = dec_bounds[1].x

    wdec = m.place(dec_unit, at=(0, 0, 0), name="wdec")
    wdec_outs = wdec.bus_positions("out")

    rdec1 = m.place(dec_unit, at=(0, 5, 0), name="rdec1")
    rdec1_outs = rdec1.bus_positions("out")

    rdec2 = None
    rdec2_outs: tuple[Vec3, ...] = ()
    if dual_read:
        rdec2 = m.place(dec_unit, at=(0, 12, 0), name="rdec2")
        rdec2_outs = rdec2.bus_positions("out")

    z_last_row = wdec_outs[-1].z
    active_words = [w for w in range(num_words) if not (zero_reg and w == 0)]

    cw_and = m.place(build_and_gate(), at=(dec_w + 2, 0, -6), name="clk_we_and")
    m.set_block((dec_w + 6, 1, -5), Block.glass())
    m.set_block((dec_w + 6, 2, -5), Block.dust(), net="clk_we")
    m.set_block((dec_w + 7, 2, -5), Block.glass())
    m.set_block((dec_w + 7, 3, -5), Block.dust(), net="clk_we")
    m.set_block((dec_w + 8, 2, -5), Block.glass())
    m.set_block((dec_w + 8, 3, -5), Block.dust(), net="clk_we")
    m.allow_net_coupling("clk_we_and.out", "clk_we")

    col_x0 = dec_w + 24
    last_col_x = col_x0 + (width - 1) * col_pitch

    cw_tap_zs = {wdec_outs[w].z + 4 for w in active_words}
    dist_cw = 3
    for z in range(-4, z_last_row + 5):
        if z in cw_tap_zs:
            m.set_block((dec_w + 8, 2, z), Block.solid(), net="clk_we")
            m.set_block((dec_w + 8, 3, z), Block.dust(), net="clk_we")
            dist_cw += 1
        elif dist_cw >= 9 and z < z_last_row + 4:
            m.set_block((dec_w + 8, 2, z), Block.glass())
            m.set_block((dec_w + 8, 3, z), Block.repeater(Direction.SOUTH, delay=1), net="clk_we")
            dist_cw = 0
        else:
            m.set_block((dec_w + 8, 2, z), Block.glass())
            m.set_block((dec_w + 8, 3, z), Block.dust(), net="clk_we")
            dist_cw += 1

    and_unit = build_and_gate()
    for w in active_words:
        z_row = wdec_outs[w].z
        z_wsp = z_row + 2
        w_sel_net = f"wsel_{w}"
        wclk_net = f"wclk_{w}"

        m.set_block((dec_w + 1, -1, z_row), Block.solid(), allow_shared_solid=True)
        m.set_block((dec_w + 1, 0, z_row), Block.dust(), net=w_sel_net)
        m.allow_net_coupling(f"wdec.out_{w}", w_sel_net)
        m.set_block((dec_w + 2, 0, z_row), Block.glass())
        m.set_block((dec_w + 2, 1, z_row), Block.dust(), net=w_sel_net)
        route_straight(
            m, (dec_w + 2, 1, z_row + 1), Direction.SOUTH, 1, support=Block.glass(), dust_since_refresh=2, net=w_sel_net
        )
        route_straight(
            m, (dec_w + 3, 1, z_row + 2), Direction.EAST, 6, support=Block.glass(), dust_since_refresh=3, net=w_sel_net
        )
        m.set_block((dec_w + 10, 0, z_row + 2), Block.glass())
        m.set_block((dec_w + 10, 1, z_row + 2), Block.repeater(Direction.EAST, delay=1), net=w_sel_net)

        m.set_block((dec_w + 9, 0, z_row + 4), Block.solid(), allow_shared_solid=True)
        m.set_block((dec_w + 9, 1, z_row + 4), Block.solid(), net="clk_we")
        m.set_block((dec_w + 9, 2, z_row + 4), Block.dust(), net="clk_we")
        m.set_block((dec_w + 10, 0, z_row + 4), Block.solid(), allow_shared_solid=True)
        m.set_block((dec_w + 10, 1, z_row + 4), Block.repeater(Direction.EAST, delay=1), net="clk_we")

        m.place(and_unit, at=(dec_w + 11, 0, z_row + 2), name=f"wand_{w}")
        m.allow_net_coupling(w_sel_net, f"wand_{w}.in_a")
        m.allow_net_coupling("clk_we", f"wand_{w}.in_b")

        m.set_block((dec_w + 15, 0, z_row + 3), Block.solid(), allow_shared_solid=True)
        m.set_block((dec_w + 15, 1, z_row + 3), Block.repeater(Direction.EAST, delay=1), net=wclk_net)
        m.allow_net_coupling(f"wand_{w}.out", wclk_net)
        m.set_block((dec_w + 16, 0, z_row + 3), Block.solid(), allow_shared_solid=True)
        m.set_block((dec_w + 16, 1, z_row + 3), Block.dust(), net=wclk_net)
        for step in range(1, 6):
            sx = dec_w + 16 + step
            sy = 1 + step
            m.set_block((sx, sy - 1, z_row + 3), Block.glass())
            m.set_block((sx, sy, z_row + 3), Block.dust(), net=wclk_net)
        m.set_block((dec_w + 21, 5, z_wsp), Block.glass())
        m.set_block((dec_w + 21, 6, z_wsp), Block.dust(), net=wclk_net)
        m.set_block((dec_w + 22, 5, z_wsp), Block.glass())
        m.set_block((dec_w + 22, 6, z_wsp), Block.repeater(Direction.EAST, delay=1), net=wclk_net)

        wclk_drop_xs = {col_x0 + b * col_pitch + 7 for b in range(width)}
        dist_wc = 0
        for x in range(dec_w + 23, last_col_x + 8):
            if x in wclk_drop_xs:
                m.set_block((x, 5, z_wsp), Block.solid(), net=wclk_net)
                m.set_block((x, 6, z_wsp), Block.dust(), net=wclk_net)
                dist_wc += 1
            elif dist_wc >= 7 and x < last_col_x + 7:
                m.set_block((x, 5, z_wsp), Block.glass())
                m.set_block((x, 6, z_wsp), Block.repeater(Direction.EAST, delay=1), net=wclk_net)
                dist_wc = 0
            else:
                m.set_block((x, 5, z_wsp), Block.glass())
                m.set_block((x, 6, z_wsp), Block.dust(), net=wclk_net)
                dist_wc += 1

    def build_read_spines(
        prefix: str,
        dec_name: str,
        dec_outs_list: tuple[Vec3, ...],
        y_sp: int,
    ) -> None:
        drop_xs = {col_x0 + b * col_pitch + 8 for b in range(width)}
        for w in range(num_words):
            z_row = dec_outs_list[w].z
            z_sp = z_row - 3
            nen_net = f"{prefix}_nen_{w}"

            m.set_block((dec_w + 1, y_sp - 1, z_row), Block.glass())
            m.set_block((dec_w + 1, y_sp, z_row), Block.target(), net=f"{dec_name}.out_{w}")
            m.set_block((dec_w + 2, y_sp - 1, z_row), Block.glass())
            m.set_block((dec_w + 2, y_sp, z_row), Block.torch(Direction.WEST), net=nen_net)
            for z_step in (z_row, z_row - 1, z_row - 2, z_sp):
                m.set_block((dec_w + 3, y_sp - 1, z_step), Block.glass())
                m.set_block((dec_w + 3, y_sp, z_step), Block.dust(), net=nen_net)
            m.set_block((dec_w + 4, y_sp - 1, z_sp), Block.glass())
            m.set_block((dec_w + 4, y_sp, z_sp), Block.repeater(Direction.EAST, delay=1), net=nen_net)

            dist_r = 0
            for x in range(dec_w + 5, last_col_x + 9):
                if x in drop_xs:
                    m.set_block((x, y_sp - 1, z_sp), Block.solid(), net=nen_net)
                    m.set_block((x, y_sp, z_sp), Block.dust(), net=nen_net)
                    dist_r += 1
                elif dist_r >= 7 and x < last_col_x + 8:
                    m.set_block((x, y_sp - 1, z_sp), Block.glass())
                    m.set_block((x, y_sp, z_sp), Block.repeater(Direction.EAST, delay=1), net=nen_net)
                    dist_r = 0
                else:
                    m.set_block((x, y_sp - 1, z_sp), Block.glass())
                    m.set_block((x, y_sp, z_sp), Block.dust(), net=nen_net)
                    dist_r += 1

    build_read_spines("r1", "rdec1", rdec1_outs, y_sp=5)
    if dual_read:
        build_read_spines("r2", "rdec2", rdec2_outs, y_sp=12)

    wdata_positions: list[Vec3] = []
    rdata1_positions: list[Vec3] = []
    rdata2_positions: list[Vec3] = []
    bus_start_z = wdec_outs[0].z
    bus_end_z = z_last_row + 2
    row_zs = {wdec_outs[w].z for w in range(num_words)}

    for b in range(width):
        x_b = col_x0 + b * col_pitch
        wd_net = f"wdata_{b}"
        r1_bus_net = f"r1_bus_{b}"
        r2_bus_net = f"r2_bus_{b}"

        m.set_block((x_b, 2, 0), Block.glass())
        m.set_block((x_b, 3, 0), Block.repeater(Direction.SOUTH, delay=1), net=wd_net)
        wdata_positions.append(Vec3(x_b, 3, 0))
        dist_wd = 0
        for z in range(1, z_last_row + 1):
            if z in row_zs:
                m.set_block((x_b, 2, z), Block.solid(), net=wd_net)
                m.set_block((x_b, 3, z), Block.dust(), net=wd_net)
                dist_wd += 1
            elif dist_wd >= 8 and z < z_last_row:
                m.set_block((x_b, 2, z), Block.glass())
                m.set_block((x_b, 3, z), Block.repeater(Direction.SOUTH, delay=1), net=wd_net)
                dist_wd = 0
            else:
                m.set_block((x_b, 2, z), Block.glass())
                m.set_block((x_b, 3, z), Block.dust(), net=wd_net)
                dist_wd += 1

        x_bus = x_b + 13
        for y_bus, b_net, out_list in (
            [(1, r1_bus_net, rdata1_positions)]
            + ([(9, r2_bus_net, rdata2_positions)] if dual_read else [])
        ):
            dist_rb = 0
            sup = Block.solid() if y_bus == 1 else Block.glass()
            for z in range(bus_start_z, bus_end_z + 1):
                m.set_block((x_bus, y_bus - 1, z), sup, allow_shared_solid=True)
                if z not in row_zs and dist_rb >= 9 and z < bus_end_z:
                    m.set_block((x_bus, y_bus, z), Block.repeater(Direction.SOUTH, delay=1), net=b_net)
                    dist_rb = 0
                else:
                    m.set_block((x_bus, y_bus, z), Block.dust(), net=b_net)
                    dist_rb += 1
            out_list.append(Vec3(x_bus, y_bus, bus_end_z))

        for w in range(num_words):
            z_row = wdec_outs[w].z
            if zero_reg and w == 0:
                continue

            m.set_block((x_b + 1, 0, z_row), Block.solid(), allow_shared_solid=True)
            m.set_block((x_b + 1, 1, z_row), Block.solid(), net=wd_net)
            m.set_block((x_b + 1, 2, z_row), Block.dust(), net=wd_net)

            m.place(dff_unit, at=(x_b + 2, 0, z_row), name=f"cell_{w}_{b}")
            m.allow_net_coupling(wd_net, f"cell_{w}_{b}.d")

            wclk_net = f"wclk_{w}"
            m.set_block((x_b + 7, 4, z_row + 3), Block.solid(), net=wclk_net)
            m.set_block((x_b + 7, 5, z_row + 3), Block.dust(), net=wclk_net)
            for step in range(1, 4):
                sx = (x_b + 7) - step
                sy = 5 - step
                m.set_block((sx, sy - 1, z_row + 3), Block.solid(), net=wclk_net, allow_shared_solid=True)
                m.set_block((sx, sy, z_row + 3), Block.dust(), net=wclk_net)
            m.set_block((x_b + 4, 0, z_row + 3), Block.solid(), allow_shared_solid=True)
            m.set_block((x_b + 4, 2, z_row + 2), Block.solid(), allow_shared_solid=True)
            m.set_block((x_b + 3, 0, z_row + 3), Block.solid(), allow_shared_solid=True)
            m.set_block((x_b + 3, 1, z_row + 3), Block.repeater(Direction.WEST, delay=1), net=wclk_net)
            m.set_block((x_b + 2, 0, z_row + 3), Block.solid(), allow_shared_solid=True)
            m.set_block((x_b + 2, 1, z_row + 3), Block.dust(), net=wclk_net)
            m.allow_net_coupling(wclk_net, f"cell_{w}_{b}.clk")

            q_net = f"q_{w}_{b}"
            m.set_block((x_b + 9, 0, z_row), Block.solid(), allow_shared_solid=True)
            m.set_block((x_b + 9, 1, z_row), Block.repeater(Direction.EAST, delay=1), net=q_net)
            m.set_block((x_b + 10, 0, z_row), Block.solid(), allow_shared_solid=True)
            m.set_block((x_b + 10, 1, z_row), Block.solid(), net=q_net)
            m.allow_net_coupling(f"cell_{w}_{b}.q", q_net)

            if dual_read:
                for ys in range(1, 9, 2):
                    m.set_block((x_b + 10, ys + 1, z_row), Block.torch(Direction.DOWN), net=q_net)
                    m.set_block((x_b + 10, ys + 2, z_row), Block.solid(), net=q_net)

            r1_nen = f"r1_nen_{w}"
            r1_gate = f"r1_gate_{w}_{b}"
            m.set_block((x_b + 8, 3, z_row - 2), Block.solid(), net=r1_nen)
            m.set_block((x_b + 8, 4, z_row - 2), Block.dust(), net=r1_nen)
            m.set_block((x_b + 9, 2, z_row - 2), Block.solid(), net=r1_nen)
            m.set_block((x_b + 9, 3, z_row - 2), Block.dust(), net=r1_nen)
            m.set_block((x_b + 10, 1, z_row - 2), Block.solid(), net=r1_nen)
            m.set_block((x_b + 10, 2, z_row - 2), Block.dust(), net=r1_nen)
            m.set_block((x_b + 11, 0, z_row - 2), Block.solid(), allow_shared_solid=True)
            m.set_block((x_b + 11, 1, z_row - 2), Block.solid(), net=r1_nen)
            m.set_block((x_b + 11, 2, z_row - 2), Block.dust(), net=r1_nen)
            m.set_block((x_b + 11, 0, z_row - 1), Block.solid(), allow_shared_solid=True)
            m.set_block((x_b + 11, 1, z_row - 1), Block.repeater(Direction.SOUTH, delay=1), net=r1_nen)
            m.set_block((x_b + 11, 0, z_row), Block.solid(), allow_shared_solid=True)
            m.set_block(
                (x_b + 11, 1, z_row),
                Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
                net=r1_gate,
            )
            m.set_block((x_b + 12, 0, z_row), Block.solid(), allow_shared_solid=True)
            m.set_block((x_b + 12, 1, z_row), Block.dust(), net=r1_bus_net)
            m.allow_net_coupling(q_net, r1_gate)
            m.allow_net_coupling(r1_nen, r1_gate)
            m.allow_net_coupling(r1_gate, r1_bus_net)

            if dual_read:
                r2_nen = f"r2_nen_{w}"
                r2_gate = f"r2_gate_{w}_{b}"
                m.set_block((x_b + 8, 10, z_row - 2), Block.solid(), net=r2_nen)
                m.set_block((x_b + 8, 11, z_row - 2), Block.dust(), net=r2_nen)
                m.set_block((x_b + 9, 9, z_row - 2), Block.solid(), net=r2_nen)
                m.set_block((x_b + 9, 10, z_row - 2), Block.dust(), net=r2_nen)
                m.set_block((x_b + 10, 9, z_row - 2), Block.glass())
                m.set_block((x_b + 10, 10, z_row - 2), Block.dust(), net=r2_nen)
                m.set_block((x_b + 11, 8, z_row - 2), Block.glass())
                m.set_block((x_b + 11, 9, z_row - 2), Block.solid(), net=r2_nen)
                m.set_block((x_b + 11, 10, z_row - 2), Block.dust(), net=r2_nen)
                m.set_block((x_b + 11, 8, z_row - 1), Block.glass())
                m.set_block((x_b + 11, 9, z_row - 1), Block.repeater(Direction.SOUTH, delay=1), net=r2_nen)
                m.set_block((x_b + 11, 8, z_row), Block.glass())
                m.set_block(
                    (x_b + 11, 9, z_row),
                    Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
                    net=r2_gate,
                )
                m.set_block((x_b + 12, 8, z_row), Block.glass())
                m.set_block((x_b + 12, 9, z_row), Block.dust(), net=r2_bus_net)
                m.allow_net_coupling(q_net, r2_gate)
                m.allow_net_coupling(r2_nen, r2_gate)
                m.allow_net_coupling(r2_gate, r2_bus_net)

    m.add_bus("waddr", wdec.bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("wdata", wdata_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("clk", cw_and.port_pos("a"), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("we", cw_and.port_pos("b"), PortDirection.INPUT, signal_dir=Direction.EAST)
    if dual_read:
        assert rdec2 is not None
        m.add_bus("raddr1", rdec1.bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
        m.add_bus("raddr2", rdec2.bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
        m.add_bus("rdata1", rdata1_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
        m.add_bus("rdata2", rdata2_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    else:
        m.add_bus("raddr", rdec1.bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
        m.add_bus("rdata", rdata1_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


def build_register_file(
    num_regs: int,
    width: int,
    *,
    zero_reg: bool = False,
    row_pitch: int | None = None,
    col_pitch: int | None = None,
    layout: LayoutConfig | str | None = None,
) -> Module:
    """Build a dual-read, single-write clocked Register File."""
    return _build_memory_array(
        name=f"regfile_{num_regs}x{width}b",
        num_words=num_regs,
        width=width,
        dual_read=True,
        zero_reg=zero_reg,
        row_pitch=row_pitch,
        col_pitch=col_pitch,
        layout=layout,
    )


def build_ram(
    num_words: int,
    width: int,
    *,
    row_pitch: int | None = None,
    col_pitch: int | None = None,
    layout: LayoutConfig | str | None = None,
) -> Module:
    """Build an addressable read/write static RAM module."""
    return _build_memory_array(
        name=f"ram_{num_words}x{width}b",
        num_words=num_words,
        width=width,
        dual_read=False,
        zero_reg=False,
        row_pitch=row_pitch,
        col_pitch=col_pitch,
        layout=layout,
    )
