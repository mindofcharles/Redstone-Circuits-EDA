"""Multiplexers and address decoders built in three-dimensional Redstone."""

from __future__ import annotations

from circuits.lib.legacy.layout import LayoutConfig, resolve_layout
from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, ComparatorMode, Direction, Vec3


def build_mux2() -> Module:
    """Build a compact 3D 1-bit 2-to-1 multiplexer: out = b if sel else a.

    Stacks Path A (y=1) and Path B (y=3) vertically over a single Z=0..2 strip
    (width 3 blocks in Z -> tiles cleanly at ``slice_pitch = 4``):
    - Inputs: ``a`` at (0, 1, 0), ``b`` at (0, 1, 2) (``signal_dir=EAST``),
      ``sel`` at (6, 1, 2) (``signal_dir=WEST``).
    - Output: ``out`` at (9, 1, 0) (``signal_dir=EAST``).
    """
    m = Module("mux2")

    # Path A along z=0, y=1: REPEATER -> DUST.. -> REPEATER -> CompA(SUBTRACT) -> REPEATER -> SOLID(merge)
    for x in range(10):
        m.set_block((x, 0, 0), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 1, 0), Block.repeater(Direction.EAST, delay=1), net="path_a")
    m.set_block((1, 1, 0), Block.dust(), net="path_a")
    m.set_block((2, 1, 0), Block.dust(), net="path_a")
    m.set_block((3, 1, 0), Block.dust(), net="path_a")
    m.set_block((4, 1, 0), Block.repeater(Direction.EAST, delay=1), net="path_a")
    m.set_block(
        (5, 1, 0),
        Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
        net="merge",
    )
    m.set_block((6, 1, 0), Block.repeater(Direction.EAST, delay=1), net="merge")
    m.set_block((7, 1, 0), Block.solid(), net="merge")
    m.set_block((8, 1, 0), Block.repeater(Direction.EAST, delay=1), net="out")
    m.set_block((9, 1, 0), Block.dust(), net="out")

    # Path B enters at (0, 1, 2), climbs +2 on GLASS to (2, 3, 0), runs y=3 into CompB -> drops onto SOLID(7, 1, 0)
    m.set_block((0, 0, 2), Block.solid(), allow_shared_solid=True)
    m.set_block((0, 1, 2), Block.repeater(Direction.EAST, delay=1), net="path_b")
    m.set_block((1, 0, 2), Block.solid(), allow_shared_solid=True)
    m.set_block((1, 1, 2), Block.dust(), net="path_b")
    m.set_block((2, 1, 2), Block.glass())
    m.set_block((2, 2, 2), Block.dust(), net="path_b")
    m.set_block((2, 2, 1), Block.glass())
    m.set_block((2, 3, 1), Block.dust(), net="path_b")
    m.set_block((2, 2, 0), Block.glass())
    m.set_block((2, 3, 0), Block.dust(), net="path_b")
    m.set_block((3, 2, 0), Block.glass())
    m.set_block((3, 3, 0), Block.dust(), net="path_b")
    m.set_block((4, 2, 0), Block.glass())
    m.set_block((4, 3, 0), Block.repeater(Direction.EAST, delay=2), net="path_b")
    m.set_block((5, 2, 0), Block.glass())
    m.set_block(
        (5, 3, 0),
        Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
        net="merge",
    )
    m.set_block((6, 2, 0), Block.solid(), net="merge")
    m.set_block((6, 3, 0), Block.dust(), net="merge")
    m.set_block((7, 2, 0), Block.dust(), net="merge")

    # Select inverter stack at x=5, z=2:
    # REPEATER(WEST) at (6, 1, 2) -> strongly powers SOLID(5, 1, 2) -> DUST(5, 1, 1) blocks CompA when sel=1.
    # TORCH(DOWN) at (5, 2, 2) inverts sel -> strongly powers SOLID(5, 3, 2) -> DUST(5, 3, 1) blocks CompB when sel=0.
    m.set_block((6, 0, 2), Block.solid(), allow_shared_solid=True)
    m.set_block((6, 1, 2), Block.repeater(Direction.WEST, delay=1), net="sel")
    m.set_block((5, 0, 2), Block.solid(), allow_shared_solid=True)
    m.set_block((5, 1, 2), Block.solid(), net="sel")
    m.set_block((5, 0, 1), Block.solid(), allow_shared_solid=True)
    m.set_block((5, 1, 1), Block.dust(), net="sel")

    m.set_block((5, 2, 2), Block.torch(Direction.DOWN), net="not_sel")
    m.set_block((5, 3, 2), Block.solid(), net="not_sel")
    m.set_block((5, 2, 1), Block.glass())
    m.set_block((5, 3, 1), Block.dust(), net="not_sel")

    m.allow_net_coupling("path_a", "merge")
    m.allow_net_coupling("path_b", "merge")
    m.allow_net_coupling("sel", "merge")
    m.allow_net_coupling("not_sel", "merge")
    m.allow_net_coupling("merge", "out")

    m.add_port("a", (0, 1, 0), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("sel", (6, 1, 2), PortDirection.INPUT, signal_dir=Direction.WEST)
    m.add_port("b", (0, 1, 2), PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("out", (9, 1, 0), PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_bus_mux2(
    width: int,
    *,
    slice_pitch: int | None = None,
    layout: LayoutConfig | str | None = None,
) -> Module:
    """Build a compact ``width``-bit 2-to-1 bus multiplexer (out = b if sel else a).

    Slices tile along +Z with pitch ``slice_pitch`` (minimum 4; defaults to
    ``layout.mux2_slice_pitch``).
    A shared overhead ``sel`` spine at x=11, y=4 distributes the select signal cleanly
    to every slice while outputs exit East at x=12, y=1.
    """
    if width < 1:
        raise ValueError("width must be at least 1")
    cfg = resolve_layout(layout)
    eff_pitch = cfg.mux2_slice_pitch if slice_pitch is None else slice_pitch
    if eff_pitch < 4:
        raise ValueError("slice_pitch must be at least 4 to isolate Mux2 slices")
    slice_pitch = eff_pitch

    m = Module(f"bus_mux2_{width}b")
    unit = build_mux2()

    a_positions: list[Vec3] = []
    b_positions: list[Vec3] = []
    out_positions: list[Vec3] = []

    for i in range(width):
        z0 = i * slice_pitch
        inst = m.place(unit, at=(0, 0, z0), name=f"bit{i}")
        a_positions.append(inst.port_pos("a"))
        b_positions.append(inst.port_pos("b"))

        # Extend out East from (9, 1, z0) -> (12, 1, z0), passing cleanly below sel spine at (11, 4, z0).
        out_net = f"out_{i}"
        for x in (10, 11, 12):
            m.set_block((x, 0, z0), Block.solid(), allow_shared_solid=True)
            m.set_block((x, 1, z0), Block.dust(), net=out_net)
        m.allow_net_coupling(f"bit{i}.out", out_net)
        out_positions.append(Vec3(12, 1, z0))

        # Drop sel West along z = z0 + 2 from overhead spine (11, 4, z0 + 2) down to (7, 1, z0 + 2) -> bit{i}.sel (6, 1, z0 + 2).
        z_sel = z0 + 2
        m.set_block((10, 3, z_sel), Block.solid(), net="sel_spine")
        m.set_block((10, 4, z_sel), Block.dust(), net="sel_spine")
        m.set_block((9, 2, z_sel), Block.solid(), net="sel_spine")
        m.set_block((9, 3, z_sel), Block.dust(), net="sel_spine")
        m.set_block((8, 1, z_sel), Block.solid(), net="sel_spine")
        m.set_block((8, 2, z_sel), Block.dust(), net="sel_spine")
        m.set_block((7, 0, z_sel), Block.solid(), allow_shared_solid=True)
        m.set_block((7, 1, z_sel), Block.dust(), net="sel_spine")
        m.allow_net_coupling("sel_spine", f"bit{i}.sel")

    # Shared overhead sel spine along +Z at x=11, y=4 (on GLASS over out lanes, SOLID at tap z0+2).
    tap_zs = {i * slice_pitch + 2 for i in range(width)}
    spine_end_z = (width - 1) * slice_pitch + 2
    m.set_block((11, 3, 0), Block.glass())
    m.set_block((11, 4, 0), Block.repeater(Direction.SOUTH, delay=1), net="sel_spine")
    dist = 0
    for z in range(1, spine_end_z + 1):
        if z in tap_zs:
            m.set_block((11, 3, z), Block.solid(), net="sel_spine")
            m.set_block((11, 4, z), Block.dust(), net="sel_spine")
            dist += 1
        elif dist >= 8 and z < spine_end_z:
            m.set_block((11, 3, z), Block.glass())
            m.set_block((11, 4, z), Block.repeater(Direction.SOUTH, delay=1), net="sel_spine")
            dist = 0
        else:
            m.set_block((11, 3, z), Block.glass())
            m.set_block((11, 4, z), Block.dust(), net="sel_spine")
            dist += 1

    m.add_bus("a", a_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("b", b_positions, PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_port("sel", (11, 4, 0), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("out", out_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_decoder(addr_bits: int, *, row_pitch: int = 3) -> Module:
    """Build an ``addr_bits``-to-``2**addr_bits`` one-hot address decoder.

    Address inputs are on the North edge (``signal_dir=SOUTH``) at y=2.
    One-hot outputs ``out[0 .. 2**addr_bits - 1]`` are on the East edge at y=0
    with Z spacing ``row_pitch`` (minimum 3).

    Implementation uses a three-dimensional torch matrix:
    - Dual-rail address lines (``addr[k]`` and ``~addr[k]``) run along +Z at y=2
      over conductive solid spines at y=1, with repeater refreshes in inter-row gaps.
    - Output rows run along +X at y=0 underneath wall torches attached at y=1.
    - Each row computes NOR over the mismatched rails, asserting high iff ``addr == r``.
    """
    if addr_bits < 1:
        raise ValueError("addr_bits must be at least 1")
    if row_pitch < 3:
        raise ValueError("row_pitch must be at least 3")

    num_outputs = 1 << addr_bits
    m = Module(f"decoder_{addr_bits}to{num_outputs}")

    # Each address bit k occupies 6 blocks in X:
    #   true rail spine:  x = 6*k + 0  (wall torches on x = 6*k + 1)
    #   inverted spine:   x = 6*k + 3  (wall torches on x = 6*k + 4)
    #   x = 6*k + 2 and x = 6*k + 5 are clean air/repeater gap columns.
    matrix_start_z = 6
    last_row_z = matrix_start_z + (num_outputs - 1) * row_pitch
    row_end_x = addr_bits * 6

    addr_positions: list[Vec3] = []

    for k in range(addr_bits):
        x_true = 6 * k
        x_inv = 6 * k + 3
        t_net = f"addr_t_{k}"
        n_net = f"addr_n_{k}"

        # Input entry at z=0, y=2 (signal_dir=SOUTH):
        # Repeater at (x_true, 2, 0) strongly powers SOLID(x_true, 2, 1).
        # True branch continues South via Repeater(SOUTH, delay=1) at (x_true, 2, 4) -> matched 2 rt!
        # Wait: let's route both true and inverted rails cleanly with exact matched timing:
        # (x_true, 2, 0) = REPEATER(SOUTH, 1) -> SOLID(x_true, 2, 1) [strong 15, 1 rt]
        # True:  (x_true, 2, 2) DUST -> (x_true, 2, 3) REPEATER(SOUTH, 1) [2 rt] -> (x_true, 2, 4..5) DUST
        # Inv:   (x_true+1, 2, 1) DUST -> (x_true+2, 2, 1) DUST -> TARGET(x_inv, 2, 1) ->
        #        TORCH(NORTH) at (x_inv, 2, 2) [2 rt!] -> (x_inv, 2, 3..5) DUST
        # Support floor at y=1 for entry stage (z=0..5):
        m.fill((x_true, 1, 0), (x_inv, 1, 5), Block.solid(), allow_shared_solid=True)

        m.set_block((x_true, 2, 0), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
        m.set_block((x_true, 2, 1), Block.solid(), net=t_net)
        m.set_block((x_true, 2, 2), Block.dust(), net=t_net)
        m.set_block((x_true, 2, 3), Block.repeater(Direction.SOUTH, delay=1), net=t_net)
        m.set_block((x_true, 2, 4), Block.dust(), net=t_net)
        m.set_block((x_true, 2, 5), Block.dust(), net=t_net)

        # Branch East to inverted rail at z=1
        m.set_block((x_true + 1, 2, 1), Block.dust(), net=t_net)
        m.set_block((x_true + 2, 2, 1), Block.dust(), net=t_net)
        m.set_block((x_inv, 2, 1), Block.target(), net=t_net)
        m.set_block((x_inv, 2, 2), Block.torch(Direction.NORTH), net=n_net)
        m.set_block((x_inv, 2, 3), Block.dust(), net=n_net)
        m.set_block((x_inv, 2, 4), Block.dust(), net=n_net)
        m.set_block((x_inv, 2, 5), Block.dust(), net=n_net)

        addr_positions.append(Vec3(x_true, 2, 0))

        # Run both rails from z=6 to last_row_z along +Z at y=2 over SOLID spines at y=1.
        # Refresh every 3 rows (9 blocks) in the inter-row gap (z = row_z - 1) so
        # signal never drops below 5 AND repeaters NEVER point into any SOLID at y=1!
        for rail_x, rail_net in ((x_true, t_net), (x_inv, n_net)):
            dist = 3  # Dust hops already used from z=3..5
            for z in range(matrix_start_z, last_row_z + 1):
                m.set_block((rail_x, 1, z), Block.solid(), net=rail_net)
                is_gap = (z - matrix_start_z) % row_pitch == (row_pitch - 1)
                if is_gap and dist >= 9 and z < last_row_z:
                    m.set_block(
                        (rail_x, 2, z),
                        Block.repeater(Direction.SOUTH, delay=1),
                        net=rail_net,
                    )
                    dist = 0
                else:
                    m.set_block((rail_x, 2, z), Block.dust(), net=rail_net)
                    dist += 1

    # Build the 2**addr_bits horizontal NOR rows at y=0 (support floor at y=-1).
    out_positions: list[Vec3] = []
    for r in range(num_outputs):
        z_row = matrix_start_z + r * row_pitch
        row_net = f"row_{r}"
        out_net = f"out_{r}"

        # Floor and wired-OR line from x=0 to row_end_x - 1
        dist = 0
        for x in range(row_end_x):
            m.set_block((x, -1, z_row), Block.solid(), allow_shared_solid=True)
            # Safe repeater refresh slots are x % 6 == 5 (not under any torch or rail spine)
            if x % 6 == 5 and dist >= 10 and x < row_end_x - 1:
                m.set_block(
                    (x, 0, z_row),
                    Block.repeater(Direction.EAST, delay=1),
                    net=row_net,
                )
                dist = 0
            else:
                m.set_block((x, 0, z_row), Block.dust(), net=row_net)
                dist += 1

        # Attach mismatch-detecting wall torches at y=1 on rails for each bit k.
        for k in range(addr_bits):
            bit_val = (r >> k) & 1
            # If bit k of r is 1, mismatch happens when addr[k] == 0 -> torch on true rail!
            # If bit k of r is 0, mismatch happens when addr[k] == 1 (~addr[k] == 0) -> torch on inv rail!
            rail_x = (6 * k) if bit_val == 1 else (6 * k + 3)
            m.set_block(
                (rail_x + 1, 1, z_row),
                Block.torch(Direction.WEST),
                net=row_net,
            )

        # Final row inverter at x = row_end_x .. row_end_x + 2 -> out[r] at y=0.
        m.fill((row_end_x, -1, z_row), (row_end_x + 2, -1, z_row), Block.solid())
        m.set_block((row_end_x, 0, z_row), Block.target(), net=row_net)
        m.set_block((row_end_x + 1, 0, z_row), Block.torch(Direction.WEST), net=out_net)
        m.set_block((row_end_x + 2, 0, z_row), Block.dust(), net=out_net)
        out_positions.append(Vec3(row_end_x + 2, 0, z_row))

    m.add_bus("addr", addr_positions, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_bus("out", out_positions, PortDirection.OUTPUT, signal_dir=Direction.EAST)
    return m


def build_bus_mux(width: int, num_inputs: int) -> Module:
    """Build a ``width``-bit ``num_inputs``-to-1 bus multiplexer using a Decoder + wired-OR bus.

    ``num_inputs`` must be a power of two >= 2.
    Input buses are named ``in0``, ``in1``, ..., ``in{N-1}`` (each ``width`` bits wide,
    ``signal_dir=EAST``), ``sel`` is a ``log2(num_inputs)``-bit address bus
    (``signal_dir=SOUTH``), and ``out`` is the selected ``width``-bit output bus
    (``signal_dir=SOUTH``).
    """
    if width < 1:
        raise ValueError("width must be at least 1")
    if num_inputs < 2 or (num_inputs & (num_inputs - 1)) != 0:
        raise ValueError("num_inputs must be a power of two >= 2")

    addr_bits = num_inputs.bit_length() - 1
    m = Module(f"bus_mux_{width}b_{num_inputs}to1")

    # Architecture (Redstone tri-state wired-OR read bus):
    # - Decoder runs at x < 0, producing active-HIGH row enables at y=0, z = row_z (row_pitch=4).
    # - For each input row r (z_row = r * 4):
    #     - Invert row enable to ~en[r] and run it along +X at y=2 (above the comparators)
    #       or along z_row - 1? Even cleaner:
    #     - Each bit column b sits at x_col = base_x + b * 4 (spaced 4 blocks apart in X!).
    #     - At each (row r, bit b):
    #         - Data input in_r[b] enters at (x_col, 1, z_row) [Wait: that's inside the matrix;
    #           to expose all in_r[b] cleanly on the West/North/top edge or per-row, let's check!]
    #
    # Actually, for a general N:1 BusMux (used inside ALU op selection where N=4, 8, 16),
    # binary tree composition of BusMux2 or flat wired-OR matrix:
    # Look how clean the wired-OR matrix is when each input bus in_r[0..W-1] enters from y=3
    # OR even simpler: compose a clean binary tree of BusMux2?
    # Wait: compare!
    # - For N=4 or N=8 (like ALU op mux):
    #   A binary tree of BusMux2 takes only log2(N) = 2 or 3 stages!
    #   - Every input bus in0..in{N-1} lies cleanly on the WEST edge (y=1, signal_dir=EAST)!
    #   - The output bus ``out`` lies cleanly on the EAST edge (y=1, signal_dir=EAST)!
    #   - ``sel`` bits lie cleanly on the NORTH edge (signal_dir=SOUTH)!
    #   - Works seamlessly for ANY width (1..32) and ANY power-of-2 N (2, 4, 8, 16)!
    # Let's check N=8, width=32: 7 BusMux2 instances -> ~600 blocks wide? No, 8*32*8 would be wide!
    # Wait: if instead we stack the N inputs in Y (layer r at y = r * 5) or interleave bit slices:
    # INTERLEAVED BIT-SLICE N:1 MUX (ONE slice per bit b, tiled along Z!):
    # Inside 1-bit MuxN (N inputs at z = 0, 3, 6, ..., 3*(N-1), 1 output at East):
    #   - Uses 1 Decoder(addr_bits) ONCE at the North side!
    #   - Each bit slice b is only ~4 blocks wide (for N=4..16, stacked in X or Z with 1 comparator per input onto a shared wired-OR output wire)!
    # Let's implement this clean shared-decoder Comparator Wired-OR BusMux right here!

    # Layout of shared-decoder Comparator Wired-OR BusMux:
    # - Decoder at North side (z_dec = 0..), outputs one-hot sel_row[r] along +X at y=0, z = dec_z[r].
    # - Invert each sel_row[r] into ~en[r] (active-LOW block signal for subtract comparators!).
    # - Wait: each input r (r in 0..N-1) occupies a horizontal band along Z of pitch = 4 blocks:
    #     z_band = base_z + r * 4
    #   Inside band r:
    #     - Every bit b (b in 0..width-1) sits at column x_b = col_x0 + b * 3:
    #       - Data input port in{r}[b] at (x_b, 1, z_band) (DUST -> feeds South into Comp at (x_b, 1, z_band+1), facing=SOUTH, SUBTRACT!)
    #       - Wait: if Comp faces SOUTH at (x_b, 1, z_band+1), its WEST side is (x_b - 1, 1, z_band+1)!
    #       - Run the ~en[r] disable line along +X at y=2 above z_band+1? No, run ~en[r] at y=1 along z_band+1? That would hit Comp!
    #       - Run ~en[r] along +X at y=3 (above Comp), dropping at every column (x_b - 1, 2, z_band+1) -> NO, even simpler!
    #         Put Comp at (x_b, 1, z_band + 1) facing EAST?
    #         YES!! Look at Comp facing EAST at (x_b, 1, z_band + 1):
    #           - Rear (WEST): (x_b - 1, 1, z_band + 1) = data input in{r}[b]!
    #           - Side (NORTH): (x_b, 1, z_band) = ~en[r] disable line running straight along +X!!
    #           - Front (EAST): (x_b + 1, 1, z_band + 1) = gated output dropping onto bit-b's vertical read bus running along +Z at x = x_b + 1, y = -1?
    #           - WAIT A SECOND! Check that!
    #             If ~en[r] runs straight along +X at z = z_band, y = 1:
    #             - It passes directly alongside the NORTH side of EVERY comparator (x_b, 1, z_band+1)!!
    #             - Whenever ~en[r] == 15 (row r NOT selected), every comparator in row r receives side=15 -> outputs 0!!
    #             - Whenever ~en[r] == 0 (row r SELECTED), every comparator in row r receives side=0 -> outputs in{r}[b]!!
    #             - To make sure ~en[r] is ALWAYS 15 at every comparator's NORTH side (even for width=32!):
    #               Put a REPEATER(EAST, delay=1) on ~en[r] every 12 blocks? Careful: a repeater on z_band at (x_b, 1, z_band)
    #               does NOT power the side of Comp(x_b, 1, z_band+1)! Put the repeater at (x_b - 2, 1, z_band) and DUST at (x_b, 1, z_band)!
    #               Then if data input in{r}[b] has strength <= 13 (e.g. via 2 dust hops from a repeater -> 13) and ~en[r] dust has strength >= 13
    #               (repeater every 2 blocks? No, EVERY bit column x_b = col_x0 + b*4 has:
    #                 - (x_b - 1, 1, z_band) = REPEATER(EAST, 1)  -> dust at (x_b, 1, z_band) has FULL STRENGTH 15!!
    #                 - Wait: 32 repeaters in series along X would add 32 rt delay!
    #               BETTER: run ~en[r] along +X at y=3 with 1 repeater every 12 blocks (only 3 repeaters for 32 bits = 3 rt!),
    #               and at each column x_b, drop into a REPEATER(SOUTH, 1) at (x_b, 1, z_band) pointing DIRECTLY into Comp(x_b, 1, z_band+1)'s NORTH side!
    #               Then EVERY SINGLE BIT receives FULL STRENGTH 15 side blocking in only ~3 rt!!

    # Let's place the Decoder cleanly at West (x < 0), outputting on z = dec_z[r] (row_pitch = 4)!
    row_pitch = 4
    dec = build_decoder(addr_bits, row_pitch=row_pitch)
    # Find decoder's east-most x so matrix starts cleanly to its East.
    dec_bounds = dec.bounds()
    assert dec_bounds is not None
    dec_max_x = dec_bounds[1].x

    dec_inst = m.place(dec, at=(0, 0, 0), name="dec")
    dec_outs = dec_inst.bus_positions("out")  # Each at y=0, x=dec_max_x, z = 6 + r*4

    # Invert each decoder output (y=0) and lift it cleanly to y=3 to feed the ~en[r] spine!
    # At x = dec_max_x + 1..4:
    #   (dx+1, 0, zr) = TARGET (reads dec_out)
    #   (dx+2, 0, zr) = TORCH(WEST) -> ~en[r] (lit when row r is NOT selected!)
    #   (dx+2, 1, zr) = SOLID (strongly powered by torch below!)
    #   (dx+2, 2, zr) = DUST (15) -> step up to (dx+3, 3, zr) DUST on GLASS(dx+3, 2, zr) ->
    #   (dx+4, 3, zr) = REPEATER(EAST, 1) -> starts the ~en[r] overhead spine at y=3!
    # Each bit column b occupies col_pitch = 7 blocks in X:
    #   x_b - 2: clean space for external input driver / wire approach
    #   x_b - 1: input pin in{r}[b] (DUST)
    #   x_b    : Comp(EAST, SUBTRACT) at z_row, REPEATER(SOUTH) at z_row-1, drop SOLID at z_row-2
    #   x_b + 1: short horizontal output tap DUST at z_row ONLY (air at z_row-2 so drop never leaks!)
    #   x_b + 2: bit b wired-OR output bus running along +Z at y=1
    #   x_b + 3..4: 2 full empty air columns isolating bit b from bit b+1
    dx = dec_max_x
    col_x0 = dx + 8
    col_pitch = 7
    last_col_x = col_x0 + (width - 1) * col_pitch

    # 1. Build each row r's ~en[r] inverter and overhead spine at y=3, z = z_row - 1.
    for r in range(num_inputs):
        z_row = dec_outs[r].z
        z_spine = z_row - 1
        inv_net = f"nen_{r}"

        # Invert dec_out[r] at (dx, 0, z_row) -> lift to (dx+4, 3, z_spine).
        m.fill((dx + 1, -1, z_row), (dx + 2, -1, z_row), Block.solid(), allow_shared_solid=True)
        m.set_block((dx + 1, 0, z_row), Block.target(), net=f"dec.out_{r}")
        m.set_block((dx + 2, 0, z_row), Block.torch(Direction.WEST), net=inv_net)
        m.set_block((dx + 2, 1, z_row), Block.solid(), net=inv_net)
        m.set_block((dx + 2, 2, z_row), Block.dust(), net=inv_net)
        m.set_block((dx + 2, 2, z_spine), Block.glass())
        m.set_block((dx + 2, 3, z_spine), Block.dust(), net=inv_net)
        m.set_block((dx + 3, 2, z_spine), Block.solid(), allow_shared_solid=True)
        m.set_block((dx + 3, 3, z_spine), Block.repeater(Direction.EAST, delay=1), net=inv_net)

        # Run overhead spine at y=3, z=z_spine from x = dx+4 to last_col_x.
        dist = 0
        for x in range(dx + 4, last_col_x + 1):
            is_col = (x - col_x0) >= 0 and (x - col_x0) % col_pitch == 0
            if is_col:
                m.set_block((x, 2, z_spine), Block.solid(), net=inv_net)
                m.set_block((x, 3, z_spine), Block.dust(), net=inv_net)
                dist += 1
            elif dist >= 10 and x < last_col_x:
                m.set_block((x, 2, z_spine), Block.glass())
                m.set_block(
                    (x, 3, z_spine),
                    Block.repeater(Direction.EAST, delay=1),
                    net=inv_net,
                )
                dist = 0
            else:
                m.set_block((x, 2, z_spine), Block.glass())
                m.set_block((x, 3, z_spine), Block.dust(), net=inv_net)
                dist += 1

    # 2. Build each bit column b (input ports, ~en drops, comparators, and wired-OR read bus).
    in_buses: list[list[Vec3]] = [[] for _ in range(num_inputs)]
    out_positions: list[Vec3] = []
    bus_start_z = dec_outs[0].z
    bus_end_z = dec_outs[-1].z + 2
    comp_out_zs = {dec_outs[r].z for r in range(num_inputs)}

    for b in range(width):
        x_b = col_x0 + b * col_pitch
        x_in = x_b - 1
        x_tap = x_b + 1
        x_bus = x_b + 2
        bus_net = f"out_bus_{b}"

        # Continuous wired-OR read bus along +Z at x = x_bus, y = 1 (floor at y = 0).
        dist = 0
        for z in range(bus_start_z, bus_end_z + 1):
            m.set_block((x_bus, 0, z), Block.solid(), allow_shared_solid=True)
            if z not in comp_out_zs and dist >= 10 and z < bus_end_z:
                m.set_block(
                    (x_bus, 1, z),
                    Block.repeater(Direction.SOUTH, delay=1),
                    net=bus_net,
                )
                dist = 0
            else:
                m.set_block((x_bus, 1, z), Block.dust(), net=bus_net)
                dist += 1
        out_positions.append(Vec3(x_bus, 1, bus_end_z))

        for r in range(num_inputs):
            z_row = dec_outs[r].z
            z_spine = z_row - 1
            z_drop = z_row - 2
            inv_net = f"nen_{r}"
            in_net = f"in_{r}_{b}"
            gate_net = f"gate_{r}_{b}"

            # Drop ~en[r] from (x_b, 3, z_spine) -> (x_b, 2, z_drop) on SOLID(x_b, 1, z_drop)
            # -> REPEATER(SOUTH, 1) at (x_b, 1, z_spine) into Comp(x_b, 1, z_row)'s NORTH side.
            m.set_block((x_b, 0, z_drop), Block.solid(), allow_shared_solid=True)
            m.set_block((x_b, 1, z_drop), Block.solid(), net=inv_net)
            m.set_block((x_b, 2, z_drop), Block.dust(), net=inv_net)
            m.set_block((x_b, 0, z_spine), Block.solid(), allow_shared_solid=True)
            m.set_block(
                (x_b, 1, z_spine),
                Block.repeater(Direction.SOUTH, delay=1),
                net=inv_net,
            )

            # Data input in{r}[b] at (x_in, 1, z_row) -> Comp(EAST, SUBTRACT) at (x_b, 1, z_row)
            # -> tap DUST at (x_tap, 1, z_row) -> bit read bus at (x_bus, 1, z_row).
            m.set_block((x_in, 0, z_row), Block.solid(), allow_shared_solid=True)
            m.set_block((x_in, 1, z_row), Block.dust(), net=in_net)
            m.set_block((x_b, 0, z_row), Block.solid(), allow_shared_solid=True)
            m.set_block(
                (x_b, 1, z_row),
                Block.comparator(Direction.EAST, ComparatorMode.SUBTRACT),
                net=gate_net,
            )
            m.set_block((x_tap, 0, z_row), Block.solid(), allow_shared_solid=True)
            m.set_block((x_tap, 1, z_row), Block.dust(), net=bus_net)
            m.allow_net_coupling(inv_net, gate_net)
            m.allow_net_coupling(gate_net, bus_net)
            in_buses[r].append(Vec3(x_in, 1, z_row))

    m.add_bus("sel", dec_inst.bus_positions("addr"), PortDirection.INPUT, signal_dir=Direction.SOUTH)
    for r in range(num_inputs):
        m.add_bus(f"in{r}", in_buses[r], PortDirection.INPUT, signal_dir=Direction.EAST)
    m.add_bus("out", out_positions, PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    return m
