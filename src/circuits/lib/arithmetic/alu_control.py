"""Two-tier glass-diode control PLA for the compact 3D ALU."""

from __future__ import annotations

from rsceda.hdl.module import Module, PortDirection
from rsceda.sim.types import Block, BlockType, Direction, Vec3


def build_alu_control_pla() -> Module:
    """Build a compact 2-tier 3D glass-diode PLA decoding 4-bit RV32I ``op`` into 9 ALU controls.

    Packs all 8 internal rails into 4 Z-rows (``z = 2, 4, 6, 8``) across two vertical
    tiers (``y = 1`` and ``y = 7``), using zero-delay one-way GLASS diodes to wired-OR
    every control signal directly onto South-exiting columns aligned with
    ``build_unified_alu_core``.

    Inputs:
    - ``op[0..3]`` on North edge (``z = 0, y = 4``, ``signal_dir = SOUTH``) at
      ``x = 8, 13, 18, 23``.

    Outputs (all ``signal_dir = SOUTH`` at ``z = 11`` except ``arith`` at ``(-2, 1, 8)`` WEST):
    - ``is_sub`` at ``(0, 4, 11)``
    - ``n_en_cin`` at ``(30, 4, 11)``
    - ``n_en_s`` at ``(34, 4, 11)``
    - ``n_en_g`` at ``(38, 8, 11)``
    - ``n_en_sltu`` at ``(41, 8, 11)``
    - ``n_en_slt`` at ``(44, 8, 11)``
    - ``n_en_sll`` at ``(47, 8, 11)``
    - ``n_en_sr`` at ``(50, 8, 11)``
    - ``arith`` at ``(-2, 1, 8)`` (``signal_dir = WEST``)
    """
    m = Module("alu_ctrl_pla")

    def _support(y: int) -> Block:
        return Block.solid() if y == 1 else Block.glass()

    def _build_rail(
        *,
        z: int,
        y: int,
        x_entry: int,
        taps: list[int],
        net: str,
        west_end: int | None = None,
    ) -> None:
        """Build a 1-row East/West rail at (y, z) with in-lane REPEATER->SOLID->REPEATER lifts at ``taps``."""
        all_xs = list(taps)
        if west_end is not None:
            all_xs.append(west_end)
        x_min = min(x_entry, min(all_xs))
        x_max = max(x_entry, max(all_xs))
        tap_set = set(taps)

        # Build East arm (x_entry + 1 .. x_max)
        if x_max > x_entry:
            dist = 0
            x = x_entry + 1
            while x <= x_max:
                if x in tap_set:
                    # Ensure strong power from West into SOLID(x, y, z)
                    m.set_block((x - 1, y - 1, z), _support(y), allow_overwrite=True)
                    m.set_block(
                        (x - 1, y, z),
                        Block.repeater(Direction.EAST, delay=1),
                        net=net,
                        allow_overwrite=True,
                    )
                    m.set_block((x, y - 1, z), _support(y), allow_shared_solid=True)
                    m.set_block((x, y, z), Block.solid(), net=net)
                    # Vertical +3 glass-diode lift along (x, x+1)
                    m.set_block((x, y + 1, z), Block.dust(), net=net)
                    m.set_block((x + 1, y + 1, z), Block.glass())
                    m.set_block((x + 1, y + 2, z), Block.dust(), net=net)
                    m.set_block((x, y + 2, z), Block.glass())
                    m.set_block((x, y + 3, z), Block.dust(), net=net)
                    if x < x_max:
                        m.set_block((x + 1, y - 1, z), _support(y), allow_shared_solid=True)
                        m.set_block((x + 1, y, z), Block.repeater(Direction.EAST, delay=1), net=net)
                        dist = 0
                        x += 2
                    else:
                        x += 1
                else:
                    m.set_block((x, y - 1, z), _support(y), allow_shared_solid=True)
                    # Avoid placing a repeater at x == x_max or right before a tap (tap overwrites x-1 anyway)
                    if dist >= 9 and x < x_max and (x + 1) not in tap_set:
                        m.set_block((x, y, z), Block.repeater(Direction.EAST, delay=1), net=net)
                        dist = 0
                    else:
                        m.set_block((x, y, z), Block.dust(), net=net)
                        dist += 1
                    x += 1

        # Build West arm (x_entry - 1 down to x_min)
        if x_min < x_entry:
            dist = 0
            x = x_entry - 1
            while x >= x_min:
                if x in tap_set:
                    # Strong power from East into SOLID(x, y, z)
                    m.set_block((x + 1, y - 1, z), _support(y), allow_overwrite=True)
                    m.set_block(
                        (x + 1, y, z),
                        Block.repeater(Direction.WEST, delay=1),
                        net=net,
                        allow_overwrite=True,
                    )
                    m.set_block((x, y - 1, z), _support(y), allow_shared_solid=True)
                    m.set_block((x, y, z), Block.solid(), net=net)
                    # Vertical +3 glass-diode lift along (x, x+1)
                    m.set_block((x, y + 1, z), Block.dust(), net=net)
                    m.set_block((x + 1, y + 1, z), Block.glass())
                    m.set_block((x + 1, y + 2, z), Block.dust(), net=net)
                    m.set_block((x, y + 2, z), Block.glass())
                    m.set_block((x, y + 3, z), Block.dust(), net=net)
                    if x > x_min:
                        m.set_block((x - 1, y - 1, z), _support(y), allow_shared_solid=True)
                        m.set_block((x - 1, y, z), Block.repeater(Direction.WEST, delay=1), net=net)
                        dist = 0
                        x -= 2
                    else:
                        x -= 1
                else:
                    m.set_block((x, y - 1, z), _support(y), allow_shared_solid=True)
                    if dist >= 9 and x > x_min and (x - 1) not in tap_set:
                        m.set_block((x, y, z), Block.repeater(Direction.WEST, delay=1), net=net)
                        dist = 0
                    else:
                        m.set_block((x, y, z), Block.dust(), net=net)
                        dist += 1
                    x -= 1

    # 1. Input entries op[0..3] at z = 0, y = 4 (x = 8, 13, 18, 23) -> rails at z = 2, 6, 4, 8
    # desc_dirs specifies whether Tier 1 descends East, West, or both from SOLID(x_in, 4, z_rail).
    entry_specs = [
        (0, 8, 2, True, (1,)),      # op[0] -> b0 East (x=12..), nb0 East (x=8..)
        (1, 13, 6, True, (1,)),     # op[1] -> b1 East (x=17..), nb1 Both (x=13)
        (2, 18, 4, True, (-1, 1)),  # op[2] -> b2 West (x=14..5) & East (x=22..47), nb2 East (x=18..)
        (3, 23, 8, False, (-1,)),   # op[3] -> b3 West only (x=19..-2)
    ]
    op_ports: list[Vec3] = []
    for bit, x_in, z_rail, has_inv, desc_dirs in entry_specs:
        b_net = f"b{bit}"
        nb_net = f"nb{bit}"
        op_ports.append(Vec3(x_in, 4, 0))
        m.set_block((x_in, 3, 0), Block.glass())
        m.set_block((x_in, 4, 0), Block.repeater(Direction.SOUTH, delay=1), net=b_net)
        for z in range(1, z_rail - 1):
            m.set_block((x_in, 3, z), Block.glass())
            m.set_block((x_in, 4, z), Block.dust(), net=b_net)
        m.set_block((x_in, 3, z_rail - 1), Block.glass())
        m.set_block((x_in, 4, z_rail - 1), Block.repeater(Direction.SOUTH, delay=1), net=b_net)
        m.set_block((x_in, 4, z_rail), Block.solid(), net=b_net)

        # Descend along z_rail from (x_in + d, 4) -> (x_in + 4*d, 1) onto Tier 1 rail
        for d in desc_dirs:
            m.set_block((x_in + d, 3, z_rail), Block.solid(), net=b_net)
            m.set_block((x_in + d, 4, z_rail), Block.dust(), net=b_net)
            m.set_block((x_in + 2 * d, 2, z_rail), Block.solid(), net=b_net)
            m.set_block((x_in + 2 * d, 3, z_rail), Block.dust(), net=b_net)
            m.set_block((x_in + 3 * d, 0, z_rail), Block.solid(), allow_shared_solid=True)
            m.set_block((x_in + 3 * d, 1, z_rail), Block.solid(), net=b_net)
            m.set_block((x_in + 3 * d, 2, z_rail), Block.dust(), net=b_net)
            m.set_block((x_in + 4 * d, 0, z_rail), Block.solid(), allow_shared_solid=True)
            m.set_block((x_in + 4 * d, 1, z_rail), Block.dust(), net=b_net)

        # Invert upward to Tier 2 rail at (x_in, 7, z_rail)
        if has_inv:
            m.set_block((x_in, 5, z_rail), Block.torch(Direction.DOWN), net=nb_net)
            m.set_block((x_in, 6, z_rail), Block.solid(), net=nb_net)
            m.set_block((x_in, 7, z_rail), Block.dust(), net=nb_net)
            m.allow_net_coupling(b_net, nb_net)

    # 2. Build all 7 primary rails (Tier 1 at y=1, Tier 2 at y=7)
    _build_rail(z=2, y=1, x_entry=12, taps=[34, 44], net="b0")
    _build_rail(z=2, y=7, x_entry=8, taps=[41, 47, 50], net="nb0")
    _build_rail(z=4, y=1, x_entry=14, taps=[5], net="b2")
    _build_rail(z=4, y=1, x_entry=22, taps=[30, 41, 44, 47], net="b2")
    _build_rail(z=4, y=7, x_entry=18, taps=[38, 50], net="nb2")
    _build_rail(z=6, y=1, x_entry=17, taps=[47, 50], net="b1")
    _build_rail(z=6, y=7, x_entry=13, taps=[38, 41, 44], net="nb1", west_end=3)
    _build_rail(z=8, y=1, x_entry=19, taps=[0], net="b3", west_end=-2)

    # 3. Compute is_cmp = ~(b2 | nb1) at (5, 4..7, 8) and build is_cmp rail at y=7, z=8
    # b2 lift landed at (5, 4, 4) -> route South on y=4 to (5, 4, 7) REPEATER(SOUTH) -> SOLID(5, 4, 8)
    for z in (5, 6):
        m.set_block((5, 3, z), Block.glass())
        m.set_block((5, 4, z), Block.dust(), net="is_cmp_in")
    m.set_block((5, 3, 7), Block.glass())
    m.set_block((5, 4, 7), Block.repeater(Direction.SOUTH, delay=1), net="is_cmp_in")
    m.allow_net_coupling("b2", "is_cmp_in")

    # nb1 ends at (3, 7, 6) -> step South-Down (3, 6, 7) -> (3, 5, 8) on SOLID(3, 4, 8) ->
    # REPEATER(EAST) at (4, 4, 8) -> SOLID(5, 4, 8)!
    m.set_block((3, 6, 6), Block.solid(), net="nb1", allow_overwrite=True)
    m.set_block((3, 5, 7), Block.solid(), net="nb1")
    m.set_block((3, 6, 7), Block.dust(), net="nb1")
    m.set_block((3, 4, 8), Block.solid(), net="nb1")
    m.set_block((3, 5, 8), Block.dust(), net="nb1")
    m.set_block((4, 3, 8), Block.glass())
    m.set_block((4, 4, 8), Block.repeater(Direction.EAST, delay=1), net="is_cmp_in")
    m.allow_net_coupling("nb1", "is_cmp_in")

    m.set_block((5, 4, 8), Block.solid(), net="is_cmp_in")
    m.set_block((5, 5, 8), Block.torch(Direction.DOWN), net="is_cmp")
    m.set_block((5, 6, 8), Block.solid(), net="is_cmp")
    m.set_block((5, 7, 8), Block.dust(), net="is_cmp")
    m.allow_net_coupling("is_cmp_in", "is_cmp")

    # is_cmp rail at y=7, z=8: runs West to x=0 (REPEATER(WEST) at x=3 isolates from nb1 drop at (3,6,7)!)
    # and East to x=34 (for n_en_s)
    m.set_block((4, 6, 8), Block.glass())
    m.set_block((4, 7, 8), Block.dust(), net="is_cmp")
    m.set_block((3, 6, 8), Block.glass())
    m.set_block((3, 7, 8), Block.repeater(Direction.WEST, delay=1), net="is_cmp")
    for x in (2, 1, 0):
        m.set_block((x, 6, 8), Block.glass())
        m.set_block((x, 7, 8), Block.dust(), net="is_cmp")
    # Extend is_cmp East from x=6 to x=34 cleanly
    dist = 0
    for x in range(6, 35):
        m.set_block((x, 6, 8), Block.glass())
        if dist >= 9 and x < 34:
            m.set_block((x, 7, 8), Block.repeater(Direction.EAST, delay=1), net="is_cmp")
            dist = 0
        else:
            m.set_block((x, 7, 8), Block.dust(), net="is_cmp")
            dist += 1

    # 4. Output columns running South on y = 4 (Tier 1) and/or y = 10 (Tier 2), merging cleanly at z = 9..11
    def _build_t1_spine(x_col: int, z_start: int, z_end: int, src_nets: list[str], out_net: str) -> None:
        for z in range(z_start, z_end + 1):
            if m.get_block((x_col, 4, z)).kind is BlockType.AIR:
                m.set_block((x_col, 3, z), Block.glass())
                m.set_block((x_col, 4, z), Block.dust(), net=out_net)
        for sn in src_nets:
            m.allow_net_coupling(sn, out_net)

    def _build_t2_spine(x_col: int, z_start: int, z_end: int, src_nets: list[str], out_net: str) -> None:
        for z in range(z_start, z_end + 1):
            if m.get_block((x_col, 10, z)).kind is BlockType.AIR:
                m.set_block((x_col, 9, z), Block.glass())
                m.set_block((x_col, 10, z), Block.dust(), net=out_net)
        for sn in src_nets:
            m.allow_net_coupling(sn, out_net)

    def _merge_t1_and_iscmp_to_y4(x_col: int, t1_z_start: int, t1_nets: list[str], out_net: str) -> None:
        """Merge Tier 1 (y=4) with is_cmp (y=7, z=8) onto y=4 output at (x_col, 4, 11)."""
        _build_t1_spine(x_col, t1_z_start, 8, t1_nets, out_net)
        m.set_block((x_col, 3, 9), Block.glass())
        m.set_block((x_col, 4, 9), Block.repeater(Direction.SOUTH, delay=1), net=out_net)
        m.set_block((x_col, 4, 10), Block.solid(), net=out_net)
        # Descend is_cmp from (x_col, 7, 8) -> (x_col, 6, 9) -> (x_col, 5, 10) on top of SOLID(x_col, 4, 10)!
        m.set_block((x_col, 6, 8), Block.solid(), net="is_cmp", allow_overwrite=True)
        m.set_block((x_col, 5, 9), Block.solid(), net="is_cmp")
        m.set_block((x_col, 6, 9), Block.dust(), net="is_cmp")
        m.set_block((x_col, 5, 10), Block.dust(), net="is_cmp")
        m.allow_net_coupling("is_cmp", out_net)
        m.set_block((x_col, 3, 11), Block.glass())
        m.set_block((x_col, 4, 11), Block.repeater(Direction.SOUTH, delay=1), net=out_net)

    def _merge_t1_and_t2_to_y8(
        x_col: int,
        t1_z_start: int,
        t1_nets: list[str],
        t2_z_start: int,
        t2_nets: list[str],
        out_net: str,
    ) -> None:
        """Merge Tier 1 (y=4, lifted via 1x1 +4 torch tower) and Tier 2 (y=10, stepped down) at y=8."""
        t1_net = f"{out_net}_t1"
        t2_net = f"{out_net}_t2"
        _build_t1_spine(x_col, t1_z_start, 8, t1_nets, t1_net)
        _build_t2_spine(x_col, t2_z_start, 8, t2_nets, t2_net)

        # Lift Tier 1 +4 via 1x1 non-inverting torch tower at (x_col, 4..8, 10)
        m.set_block((x_col, 3, 9), Block.glass())
        m.set_block((x_col, 4, 9), Block.repeater(Direction.SOUTH, delay=1), net=t1_net)
        m.set_block((x_col, 4, 10), Block.solid(), net=t1_net)
        m.set_block((x_col, 5, 10), Block.torch(Direction.DOWN), net=t1_net)
        m.set_block((x_col, 6, 10), Block.solid(), net=t1_net)
        m.set_block((x_col, 7, 10), Block.torch(Direction.DOWN), net=t1_net)
        m.set_block((x_col, 8, 10), Block.solid(), net=out_net)

        # Drop Tier 2 from (x_col, 10, 8) -> (x_col, 9, 9) -> (x_col, 9, 10) directly onto SOLID(x_col, 8, 10)!
        m.set_block((x_col, 9, 8), Block.solid(), net=t2_net, allow_overwrite=True)
        m.set_block((x_col, 8, 9), Block.solid(), net=t2_net)
        m.set_block((x_col, 9, 9), Block.dust(), net=t2_net)
        m.set_block((x_col, 9, 10), Block.dust(), net=t2_net)

        m.set_block((x_col, 7, 11), Block.glass())
        m.set_block((x_col, 8, 11), Block.repeater(Direction.SOUTH, delay=1), net=out_net)
        m.allow_net_coupling(t1_net, t2_net)
        m.allow_net_coupling(t1_net, out_net)
        m.allow_net_coupling(t2_net, out_net)

    # is_sub (x=0): b3 | is_cmp -> (0, 4, 11)
    _merge_t1_and_iscmp_to_y4(0, 8, ["b3"], "out_is_sub")

    # n_en_cin (x=30): b2 only -> (30, 4, 11)
    _build_t1_spine(30, 4, 10, ["b2"], "out_n_en_cin")
    m.set_block((30, 3, 11), Block.glass())
    m.set_block((30, 4, 11), Block.repeater(Direction.SOUTH, delay=1), net="out_n_en_cin")

    # n_en_s (x=34): b0 | is_cmp -> (34, 4, 11)
    _merge_t1_and_iscmp_to_y4(34, 2, ["b0"], "out_n_en_s")

    # n_en_g (x=38): nb2 | nb1 only (Tier 2) -> step down (38, 10, 8) -> (38, 9, 9) -> (38, 8, 10) -> (38, 8, 11)
    _build_t2_spine(38, 4, 8, ["nb2", "nb1"], "out_n_en_g")
    m.set_block((38, 9, 8), Block.solid(), net="out_n_en_g", allow_overwrite=True)
    m.set_block((38, 8, 9), Block.solid(), net="out_n_en_g")
    m.set_block((38, 9, 9), Block.dust(), net="out_n_en_g")
    m.set_block((38, 7, 10), Block.glass())
    m.set_block((38, 8, 10), Block.dust(), net="out_n_en_g")
    m.set_block((38, 7, 11), Block.glass())
    m.set_block((38, 8, 11), Block.repeater(Direction.SOUTH, delay=1), net="out_n_en_g")

    # n_en_sltu (x=41): b2 | nb1 | nb0 -> (41, 8, 11)
    _merge_t1_and_t2_to_y8(41, 4, ["b2"], 2, ["nb0", "nb1"], "out_n_en_sltu")

    # n_en_slt (x=44): b2 | b0 | nb1 -> (44, 8, 11)
    _merge_t1_and_t2_to_y8(44, 2, ["b0", "b2"], 6, ["nb1"], "out_n_en_slt")

    # n_en_sll (x=47): b2 | b1 | nb0 -> (47, 8, 11)
    _merge_t1_and_t2_to_y8(47, 4, ["b2", "b1"], 2, ["nb0"], "out_n_en_sll")

    # n_en_sr (x=50): b1 | nb2 | nb0 -> (50, 8, 11)
    _merge_t1_and_t2_to_y8(50, 6, ["b1"], 2, ["nb0", "nb2"], "out_n_en_sr")

    m.add_bus("op", op_ports, PortDirection.INPUT, signal_dir=Direction.SOUTH)
    m.add_port("is_sub", (0, 4, 11), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("n_en_cin", (30, 4, 11), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("n_en_s", (34, 4, 11), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("n_en_g", (38, 8, 11), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("n_en_sltu", (41, 8, 11), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("n_en_slt", (44, 8, 11), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("n_en_sll", (47, 8, 11), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("n_en_sr", (50, 8, 11), PortDirection.OUTPUT, signal_dir=Direction.SOUTH)
    m.add_port("arith", (-2, 1, 8), PortDirection.OUTPUT, signal_dir=Direction.WEST)
    return m
