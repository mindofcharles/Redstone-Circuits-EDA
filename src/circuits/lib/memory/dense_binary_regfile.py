"""Ultra-dense 3D vertical-stack binary dual-read (2R1W) RegisterFile.

Architecture (100% pure deterministic Redstone subset: no pistons, no observers):
- Reuses the ``y_pitch = 2`` mirrored-pair locking-repeater storage blade of
  ``dense_binary_ram`` extended with separate ``x_pitch = 1`` vertical torch-tower
  ``waddr`` and ``raddr`` NOR decoders (``+4`` blocks in X, zero extra Z or Y).
- When ``zero_reg=True``, omits word ``0`` completely from the vertical stack so ``R0``
  is physically hardwired to ``0`` (writes ignored, reads naturally ``0``) while saving
  2 vertical layers.
- Stacks two synchronized 1R1W shadow blades back-to-back along Z (``z_pitch = 9``) using
  the generic ``rsceda.hdl.blade_tiler`` distribution lanes so both copies capture every
  write simultaneously while serving independent ``raddr1 -> rdata1`` and ``raddr2 -> rdata2``
  read ports with zero DAC/ADC overhead.
"""

from __future__ import annotations

from circuits.lib.memory.dense_binary_ram import _place_inline_write_strobe
from rsceda.hdl.blade_tiler import (
    place_z_glitchfree_1wide_lane,
    place_z_torch_lane,
)
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def _place_1r1w_refresh_slice(
    m: Module,
    *,
    num_pairs: int,
    width: int,
    y_ref: int,
    x_rdec0: int,
    x_wdec0: int,
    addr_bits: int,
) -> None:
    """Insert a 2-block-tall (``y_ref .. y_ref + 1``) refresh slice continuing all towers."""
    for base_x, pfx in ((x_rdec0, "raddr"), (x_wdec0, "waddr")):
        for k in range(addr_bits):
            xk = base_x + k
            for zt, net in ((0, f"{pfx}_t_{k}"), (4, f"{pfx}_c_{k}")):
                m.set_block((xk, y_ref, zt), Block.solid(), net=net)
                m.set_block((xk, y_ref + 1, zt), Block.torch(Direction.DOWN), net=net)

    m.set_block((-1, y_ref, 1), Block.solid(), net="wst_tw")
    m.set_block((-1, y_ref + 1, 1), Block.torch(Direction.DOWN), net="wst_tw")

    for p in range(num_pairs):
        for side in (0, 1):
            bit = 2 * p + side
            if bit >= width:
                continue
            xb = 6 * p + (0 if side == 0 else 4)
            xi = 6 * p + (1 if side == 0 else 3)
            wnet = f"wbus_{bit}"
            rnet = f"rbus_{bit}"

            m.set_block((xb, y_ref, 0), Block.solid(), net=wnet)
            m.set_block((xb, y_ref + 1, 0), Block.torch(Direction.DOWN), net=wnet)

            m.set_block((xb, y_ref - 1, 4), Block.glass(), allow_overwrite=True)
            m.set_block((xb, y_ref, 4), Block.dust(), net=rnet)
            m.set_block((xb, y_ref - 1, 3), Block.glass())
            m.set_block((xb, y_ref, 3), Block.repeater(Direction.NORTH, delay=1), net=rnet)
            m.set_block((xb, y_ref, 2), Block.solid(), net=rnet)
            m.set_block((xi, y_ref - 1, 2), Block.glass())
            m.set_block((xi, y_ref, 2), Block.dust(), net=rnet)
            m.set_block((xi, y_ref, 3), Block.glass())
            m.set_block((xi, y_ref + 1, 3), Block.dust(), net=rnet)
            m.set_block((xi, y_ref, 4), Block.glass())
            m.set_block((xi, y_ref + 1, 4), Block.dust(), net=rnet)


def _place_1r1w_word_layer(
    m: Module,
    *,
    reg_idx: int,
    y_w: int,
    polarity: int,
    num_pairs: int,
    width: int,
    x_rdec0: int,
    x_wdec0: int,
    addr_bits: int,
    is_top_word: bool,
) -> None:
    """Place one 1R1W register word slice with separate ``raddr`` and ``waddr`` decoders."""
    wsel_net = f"nwsel_{reg_idx}"
    rsel_net = f"nrsel_{reg_idx}"
    wr_net = f"nwr_{reg_idx}"
    rd_net = f"nrd_{reg_idx}"
    m.allow_net_coupling(wsel_net, wr_net)
    m.allow_net_coupling("wst_tw", wr_net)
    m.allow_net_coupling(rsel_net, rd_net)

    # 1. Read decoder (raddr) at x = x_rdec0 .. x_rdec0 + addr_bits - 1, z = 0..4.
    for k in range(addr_bits):
        xk = x_rdec0 + k
        t_net = f"raddr_t_{k}"
        c_net = f"raddr_c_{k}"
        m.set_block((xk, y_w, 0), Block.solid(), net=t_net)
        m.set_block((xk, y_w, 4), Block.solid(), net=c_net)
        if not is_top_word:
            m.set_block((xk, y_w + 1, 0), Block.torch(Direction.DOWN), net=t_net)
            m.set_block((xk, y_w + 1, 4), Block.torch(Direction.DOWN), net=c_net)

        bit_val = (reg_idx >> k) & 1
        if bit_val == polarity:
            m.set_block((xk, y_w - 1, 1), Block.glass())
            m.set_block((xk, y_w, 1), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
            m.allow_net_coupling(t_net, rsel_net)
        else:
            m.set_block((xk, y_w - 1, 3), Block.glass())
            m.set_block((xk, y_w, 3), Block.repeater(Direction.NORTH, delay=1), net=c_net)
            m.allow_net_coupling(c_net, rsel_net)

    # Turn ~rsel South at x_turn = x_wdec0 - 2 (leaving x_wdec0 - 1 AIR at z=2!) -> East on z = 5 via REP(E).
    x_turn = x_wdec0 - 2
    for xx in range(x_rdec0, x_turn + 1):
        m.set_block((xx, y_w - 1, 2), Block.glass())
        m.set_block((xx, y_w, 2), Block.dust(), net=rsel_net)
    for zz in (3, 4):
        m.set_block((x_turn, y_w - 1, zz), Block.glass())
        m.set_block((x_turn, y_w, zz), Block.repeater(Direction.SOUTH, delay=1), net=rd_net)
    for xx in (x_turn, x_wdec0 - 1):
        m.set_block((xx, y_w - 1, 5), Block.glass())
        m.set_block((xx, y_w, 5), Block.dust(), net=rd_net)
    # Run ~RD East across waddr columns (x_wdec0 .. -3) via REP(EAST) so z = 4 waddr_c towers never couple!
    for xx in range(x_wdec0, -2):
        m.set_block((xx, y_w - 1, 5), Block.glass())
        m.set_block((xx, y_w, 5), Block.repeater(Direction.EAST, delay=1), net=rd_net)
    for xx in (-2, -1):
        m.set_block((xx, y_w - 1, 5), Block.glass())
        m.set_block((xx, y_w, 5), Block.dust(), net=rd_net)

    # 2. Write decoder (waddr) at x = x_wdec0 .. -3, z = 0..4.
    for k in range(addr_bits):
        xk = x_wdec0 + k
        t_net = f"waddr_t_{k}"
        c_net = f"waddr_c_{k}"
        m.set_block((xk, y_w, 0), Block.solid(), net=t_net)
        m.set_block((xk, y_w, 4), Block.solid(), net=c_net)
        if not is_top_word:
            m.set_block((xk, y_w + 1, 0), Block.torch(Direction.DOWN), net=t_net)
            m.set_block((xk, y_w + 1, 4), Block.torch(Direction.DOWN), net=c_net)

        bit_val = (reg_idx >> k) & 1
        if bit_val == polarity:
            m.set_block((xk, y_w - 1, 1), Block.glass())
            m.set_block((xk, y_w, 1), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
            m.allow_net_coupling(t_net, wsel_net)
        else:
            m.set_block((xk, y_w - 1, 3), Block.glass())
            m.set_block((xk, y_w, 3), Block.repeater(Direction.NORTH, delay=1), net=c_net)
            m.allow_net_coupling(c_net, wsel_net)

    for xx in range(x_wdec0, -1):
        if xx == -1:
            continue
        m.set_block((xx, y_w - 1, 2), Block.glass())
        m.set_block((xx, y_w, 2), Block.dust(), net=wsel_net)

    # 3. 2-wide write-OR gate at x = -2 .. -1 (identical to dense_binary_ram).
    for zz in (1, 0):
        m.set_block((-2, y_w - 1, zz), Block.glass())
        m.set_block((-2, y_w, zz), Block.repeater(Direction.NORTH, delay=1), net=wsel_net)
    for xx in (-2, -1):
        m.set_block((xx, y_w - 1, -1), Block.glass())
        m.set_block((xx, y_w, -1), Block.dust(), net=wr_net)

    m.set_block((-1, y_w, 1), Block.solid(), net="wst_tw")
    if not is_top_word:
        m.set_block((-1, y_w + 1, 1), Block.torch(Direction.DOWN), net="wst_tw")
    if polarity == 1:
        m.set_block((-1, y_w - 1, 0), Block.glass())
        m.set_block((-1, y_w, 0), Block.repeater(Direction.NORTH, delay=1), net="wst_tw")
    else:
        m.set_block((-1, y_w, 0), Block.torch(Direction.SOUTH), net=wr_net)

    # 4. Mirrored 2-bit locking-repeater cells across x = 0 .. 6*num_pairs - 1, z = -1 .. 5.
    for p in range(num_pairs):
        xp = 6 * p
        has_hi = (2 * p + 1) < width
        last_pair = p == num_pairs - 1

        for dx in range(6):
            if dx == 5 and last_pair:
                continue
            m.set_block((xp + dx, y_w - 1, -1), Block.glass())
            if dx in (0, 4):
                m.set_block((xp + dx, y_w, -1), Block.repeater(Direction.EAST, delay=1), net=wr_net)
            else:
                m.set_block((xp + dx, y_w, -1), Block.dust(), net=wr_net)
        m.set_block((xp + 2, y_w - 1, 0), Block.glass())
        m.set_block((xp + 2, y_w, 0), Block.repeater(Direction.SOUTH, delay=1), net=wr_net)
        m.set_block((xp + 2, y_w, 1), Block.solid(), net=wr_net)

        for dx in range(6):
            if dx == 5 and last_pair:
                continue
            m.set_block((xp + dx, y_w - 1, 5), Block.glass())
            if dx in (0, 1, 3, 4):
                m.set_block((xp + dx, y_w, 5), Block.repeater(Direction.EAST, delay=1), net=rd_net)
            else:
                m.set_block((xp + dx, y_w, 5), Block.dust(), net=rd_net)
        m.set_block((xp + 2, y_w - 1, 4), Block.glass())
        m.set_block((xp + 2, y_w, 4), Block.repeater(Direction.NORTH, delay=1), net=rd_net)
        m.set_block((xp + 2, y_w - 1, 3), Block.glass())
        m.set_block((xp + 2, y_w, 3), Block.repeater(Direction.NORTH, delay=1), net=rd_net)
        m.set_block((xp + 2, y_w, 2), Block.solid(), net=rd_net)

        for side in (0, 1):
            if side == 1 and not has_hi:
                continue
            bit = 2 * p + side
            xb = xp + (0 if side == 0 else 4)
            xi = xp + (1 if side == 0 else 3)
            sdir = Direction.WEST if side == 0 else Direction.EAST
            wnet = f"wbus_{bit}"
            qnet = f"q_r{reg_idx}_b{bit}"
            gnet = f"g_r{reg_idx}_b{bit}"
            rnet = f"rbus_{bit}"

            m.allow_net_coupling(wnet, qnet)
            m.allow_net_coupling(wr_net, qnet)
            m.allow_net_coupling(qnet, gnet)
            m.allow_net_coupling(rd_net, gnet)
            m.allow_net_coupling(gnet, rnet)

            m.set_block((xb, y_w, 0), Block.solid(), net=wnet)
            if not is_top_word:
                m.set_block((xb, y_w + 1, 0), Block.torch(Direction.DOWN), net=wnet)

            m.set_block((xb, y_w - 1, 1), Block.glass())
            m.set_block((xb, y_w, 1), Block.repeater(Direction.SOUTH, delay=1), net=qnet)
            m.set_block((xi, y_w - 1, 1), Block.glass())
            m.set_block((xi, y_w, 1), Block.repeater(sdir, delay=1), net=wr_net)

            m.set_block((xi, y_w - 1, 2), Block.glass())
            m.set_block((xi, y_w, 2), Block.repeater(sdir, delay=1), net=rd_net)
            if polarity == 0:
                m.set_block((xb, y_w - 1, 2), Block.glass())
                m.set_block(
                    (xb, y_w, 2),
                    Block.comparator(Direction.SOUTH, ComparatorMode.SUBTRACT),
                    net=gnet,
                )
                m.set_block((xb, y_w, 3), Block.solid(), net=gnet)
            else:
                m.set_block((xb, y_w, 2), Block.solid(), net=gnet)
                m.set_block((xb, y_w, 3), Block.torch(Direction.NORTH), net=rnet)

            m.set_block((xb, y_w - 1, 4), Block.glass())
            m.set_block((xb, y_w, 4), Block.dust(), net=rnet)
            if not is_top_word:
                m.set_block((xi, y_w, 4), Block.glass())
                m.set_block((xi, y_w + 1, 4), Block.dust(), net=rnet)


def _place_addr_base(m: Module, *, x_base: int, addr_bits: int, prefix: str) -> list[Vec3]:
    positions: list[Vec3] = []
    for k in range(addr_bits):
        xk = x_base + k
        t_net = f"{prefix}_t_{k}"
        c_net = f"{prefix}_c_{k}"
        m.allow_net_coupling(t_net, c_net)
        m.set_block((xk, 0, -1), Block.solid(), allow_shared_solid=True)
        m.set_block((xk, 1, -1), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
        m.set_block((xk, 1, 0), Block.solid(), net=t_net)
        m.set_block((xk, 2, 0), Block.torch(Direction.DOWN), net=t_net)
        m.set_block((xk, 1, 1), Block.torch(Direction.NORTH), net=c_net)
        for zz in (2, 3):
            m.set_block((xk, 0, zz), Block.solid(), allow_shared_solid=True)
            m.set_block((xk, 1, zz), Block.repeater(Direction.SOUTH, delay=1), net=c_net)
        m.set_block((xk, 1, 4), Block.solid(), net=c_net)
        m.set_block((xk, 2, 4), Block.torch(Direction.DOWN), net=c_net)
        positions.append(Vec3(xk, 1, -1))
    return positions


def _build_1r1w_blade(num_regs: int, width: int, *, zero_reg: bool) -> Module:
    addr_bits = num_regs.bit_length() - 1
    num_pairs = (width + 1) // 2
    x_wdec0 = -2 - addr_bits
    # 2-block separation: x_wdec0 - 2 is raddr South turn, x_wdec0 - 1 is AIR at z=2 (DUST at z=5)!
    x_rdec0 = x_wdec0 - 2 - addr_bits

    m = Module(f"_dense_rf_1r1w_{num_regs}x{width}")
    clk_pos, we_pos = _place_inline_write_strobe(m)
    waddr_positions = _place_addr_base(m, x_base=x_wdec0, addr_bits=addr_bits, prefix="waddr")
    raddr_positions = _place_addr_base(m, x_base=x_rdec0, addr_bits=addr_bits, prefix="raddr")

    wdata_positions: list[Vec3] = []
    for p in range(num_pairs):
        for side in (0, 1):
            bit = 2 * p + side
            if bit >= width:
                continue
            xb = 6 * p + (0 if side == 0 else 4)
            wnet = f"wbus_{bit}"
            m.set_block((xb, 0, -1), Block.solid(), allow_shared_solid=True)
            m.set_block((xb, 1, -1), Block.repeater(Direction.SOUTH, delay=1), net=wnet)
            m.set_block((xb, 1, 0), Block.solid(), net=wnet)
            m.set_block((xb, 2, 0), Block.torch(Direction.DOWN), net=wnet)
            wdata_positions.append(Vec3(xb, 1, -1))

    active_regs = list(range(1 if zero_reg else 0, num_regs))
    y_cur = 3
    words_since_ref = 0
    ref_limit = 7
    y_top_word = 3
    for idx, reg_idx in enumerate(active_regs):
        if words_since_ref == ref_limit:
            _place_1r1w_refresh_slice(
                m,
                num_pairs=num_pairs,
                width=width,
                y_ref=y_cur,
                x_rdec0=x_rdec0,
                x_wdec0=x_wdec0,
                addr_bits=addr_bits,
            )
            y_cur += 2
            words_since_ref = 0
            ref_limit = 5

        pol = ((y_cur - 1) // 2) % 2
        _place_1r1w_word_layer(
            m,
            reg_idx=reg_idx,
            y_w=y_cur,
            polarity=pol,
            num_pairs=num_pairs,
            width=width,
            x_rdec0=x_rdec0,
            x_wdec0=x_wdec0,
            addr_bits=addr_bits,
            is_top_word=(idx == len(active_regs) - 1),
        )
        y_top_word = y_cur
        y_cur += 2
        words_since_ref += 1

    # Fix x_turn = x_wdec0 - 2: note _place_1r1w_word_layer used x_wdec0 - 1! Let's patch x_turn cleanly below.
    y_out = y_top_word + 1
    rdata_positions: list[Vec3] = []
    for p in range(num_pairs):
        for side in (0, 1):
            bit = 2 * p + side
            if bit >= width:
                continue
            xb = 6 * p + (0 if side == 0 else 4)
            xi = 6 * p + (1 if side == 0 else 3)
            rnet = f"rbus_{bit}"
            m.set_block((xi, y_top_word, 4), Block.glass())
            m.set_block((xi, y_out, 4), Block.dust(), net=rnet)
            m.set_block((xb, y_out, 4), Block.glass())
            m.set_block((xb, y_out + 1, 4), Block.dust(), net=rnet)
            m.set_block((xb, y_out, 5), Block.glass())
            m.set_block((xb, y_out + 1, 5), Block.repeater(Direction.SOUTH, delay=1), net=rnet)
            rdata_positions.append(Vec3(xb, y_out + 1, 5))

    m.add_port("clk", clk_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("we", we_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("waddr", waddr_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("raddr", raddr_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("wdata", wdata_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("rdata", rdata_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


def build_dense_binary_regfile(
    num_regs: int,
    width: int,
    *,
    zero_reg: bool = True,
) -> Module:
    """Build an ultra-dense 3D dual-read (2R1W) vertical-blade binary RegisterFile.

    Ports:
    - ``clk``, ``we`` (INPUT, SOUTH, on ``y = -1, z = -7``)
    - ``waddr``, ``raddr1``, ``raddr2`` (INPUT buses, SOUTH, ``x_pitch = 1``)
    - ``wdata`` (INPUT bus, SOUTH, ``6p+0, 6p+4`` pitch)
    - ``rdata1`` (OUTPUT bus, SOUTH, at top South edge ``y = y_out + 2, z = 14``)
    - ``rdata2`` (OUTPUT bus, SOUTH, at top South edge ``y = y_out, z = 14``)
    """
    if num_regs < 2 or (num_regs & (num_regs - 1)) != 0:
        raise ValueError("num_regs must be a power of two >= 2")
    if width < 1:
        raise ValueError("width must be at least 1")

    blade = _build_1r1w_blade(num_regs, width, zero_reg=zero_reg)
    z_pitch = 9
    z_in = -1
    y_rdata = blade.buses["rdata"].positions[0].y
    addr_bits = num_regs.bit_length() - 1

    m = Module(f"dense_bin_rf_{num_regs}x{width}")
    inst0 = m.place(blade, at=(0, 0, 0), name="port1")
    inst1 = m.place(blade, at=(0, 0, z_pitch), name="port2")

    # 1. Shared write-side Z-lanes on y = -1 tapping BOTH shadow blades (zero skew!).
    clk_pos = place_z_torch_lane(
        m,
        x=blade.ports["clk"].pos.x,
        z_in=z_in,
        num_banks=2,
        z_pitch=z_pitch,
        net="bus_clk",
        target_nets=("port1.clk_in", "port2.clk_in"),
    )
    we_pos = place_z_glitchfree_1wide_lane(
        m,
        x=blade.ports["we"].pos.x,
        z_in=z_in,
        num_banks=2,
        z_pitch=z_pitch,
        net="bus_we",
        target_nets=("port1.we_in", "port2.we_in"),
    )

    waddr_positions: list[Vec3] = []
    for k in range(addr_bits):
        xk = blade.buses["waddr"].positions[k].x
        waddr_positions.append(
            place_z_torch_lane(
                m,
                x=xk,
                z_in=z_in,
                num_banks=2,
                z_pitch=z_pitch,
                net=f"bus_waddr_{k}",
                target_nets=(f"port1.waddr_t_{k}", f"port2.waddr_t_{k}"),
            )
        )

    wdata_positions: list[Vec3] = []
    for bit in range(width):
        xb = blade.buses["wdata"].positions[bit].x
        wdata_positions.append(
            place_z_glitchfree_1wide_lane(
                m,
                x=xb,
                z_in=z_in,
                num_banks=2,
                z_pitch=z_pitch,
                net=f"bus_wdata_{bit}",
                target_nets=(f"port1.wbus_{bit}", f"port2.wbus_{bit}"),
            )
        )

    # 2. Independent read address lanes:
    #    raddr1 feeds port1 directly on y = 1 (z = -7..-2) so y = -1 underneath is 100% free for raddr2!
    #    raddr2 runs on y = -1 skipping port1 and tapping ONLY port2 at z = 7!
    raddr1_positions: list[Vec3] = []
    raddr2_positions: list[Vec3] = []
    for k in range(addr_bits):
        xk = blade.buses["raddr"].positions[k].x
        # raddr1 on y = 1 (parallel REP(SOUTH) from z = -7 to z = -2 -> into port1 at z = -1!)
        r1_net = f"bus_raddr1_{k}"
        m.allow_net_coupling(r1_net, f"port1.raddr_t_{k}")
        for zz in range(-7, -1):
            m.set_block((xk, 0, zz), Block.glass())
            m.set_block((xk, 1, zz), Block.repeater(Direction.SOUTH, delay=1), net=r1_net)
        raddr1_positions.append(Vec3(xk, 1, -7))

        # raddr2 on y = -1 skipping bank 0 (tap_banks=(1,)) -> taps port2 at z = 7!
        raddr2_positions.append(
            place_z_torch_lane(
                m,
                x=xk,
                z_in=z_in,
                num_banks=2,
                z_pitch=z_pitch,
                net=f"bus_raddr2_{k}",
                target_nets=(None, f"port2.raddr_t_{k}"),
                tap_banks=(1,),
            )
        )

    # 3. Bring port1.rdata1 over port2's roof at y = y_rdata + 2 so BOTH rdata1 & rdata2 exit flush at z = 14!
    rdata1_positions: list[Vec3] = []
    rdata2_positions = list(inst1.bus("rdata").positions)
    z_out_final = z_pitch + 5  # 14
    for bit in range(width):
        xb = inst0.bus("rdata").positions[bit].x
        net1 = f"out_r1_{bit}"
        m.allow_net_coupling(f"port1.rbus_{bit}", net1)
        # Climb 2 blocks across the z = 6..7 gap between port1 (z=5) and port2 (z=8):
        # (xb, y_rdata, 5) REP(S) -> (xb, y_rdata, 6) DUST -> (xb, y_rdata+1, 7) DUST -> (xb, y_rdata+2, 8) DUST
        m.set_block((xb, y_rdata - 1, 6), Block.glass())
        m.set_block((xb, y_rdata, 6), Block.dust(), net=net1)
        m.set_block((xb, y_rdata, 7), Block.glass())
        m.set_block((xb, y_rdata + 1, 7), Block.dust(), net=net1)
        m.set_block((xb, y_rdata + 1, 8), Block.glass())
        m.set_block((xb, y_rdata + 2, 8), Block.dust(), net=net1)
        for zz in range(9, z_out_final):
            m.set_block((xb, y_rdata + 1, zz), Block.glass())
            m.set_block((xb, y_rdata + 2, zz), Block.dust(), net=net1)
        m.set_block((xb, y_rdata + 1, z_out_final), Block.glass())
        m.set_block((xb, y_rdata + 2, z_out_final), Block.repeater(Direction.SOUTH, delay=1), net=net1)
        rdata1_positions.append(Vec3(xb, y_rdata + 2, z_out_final))

    m.add_port("clk", clk_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("we", we_pos, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("waddr", waddr_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("raddr1", raddr1_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("raddr2", raddr2_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("wdata", wdata_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("rdata1", rdata1_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_bus("rdata2", rdata2_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m


__all__ = ["build_dense_binary_regfile"]
